"""Publish a Mila model package to the HuggingFace Hub.

Every failure during the first manual publish was a mismatch nobody checked: a stale
digest, a path that differed between the manifest and the upload, a file quietly missing.
So this validates before it uploads and verifies after, and it is safe to re-run --
anything already correct on the Hub is skipped.

The repository does not have to exist. One that does not is created private, filled, verified,
and only then made public -- so a partly uploaded model is never reachable. One that already
exists keeps whatever visibility it has: taking a live model private to replace a small file
would be an outage caused by the tool meant to maintain it.

A build that needs a newer Mila than the one it replaces leaves the replaced commit tagged
mila-<major>.<minor>, after that commit's own minimum, so an older Mila still installs it.

Usage:
    python publish_model.py <package-dir> --repo <owner>/<name> [--dry-run]
    python publish_model.py --repo <owner>/<name> --superseded-by <owner>/<name> [--dry-run]

The second form publishes no weights. It names the model that replaces this one in the repository's
mila.json, and on the first line of its card, in one commit that changes nothing else.

The package directory is the one ExportArtifact --package builds: mila.json and every file it
declares, plus the model card (README.md) and any NOTICE. It is the only shape accepted -- the
manifest published is the one the package was assembled with, so there is no second copy of it
to drift.

Authentication: HF_TOKEN, MILA_HF_TOKEN, or a stored `hf auth login` token. The token
needs write access to the target repository and is never printed.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

try:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError
except ImportError:
    sys.exit(
        "huggingface_hub is not installed.\n"
        "Install it into the converter venv:\n"
        "  Lib/Tools/Converters/.venv/Scripts/python.exe -m pip install -U huggingface_hub"
    )

# Small files published verbatim from the package directory, in upload order. They go first:
# a mistake in them is then visible before a multi-gigabyte transfer.
#
# NOTICE is here because a license can require its attribution to travel in a file of that
# name rather than inside LICENSE -- Llama does. Absent from this list it would sit in the
# package directory and never be uploaded, which is the shape of failure this script exists to
# prevent: a repository that looks published and is not compliant.
PACKAGE_FILES = ["mila.json", "README.md", "LICENSE", "NOTICE"]


def sha256_of(path: Path, chunk=1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(package_dir: Path) -> dict:
    manifest_path = package_dir / "mila.json"
    if not manifest_path.is_file():
        sys.exit(f"No mila.json in {package_dir}. Build the package with ExportArtifact --package.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def declared_files(manifest: dict) -> dict:
    """Hub path -> (sha256, bytes) for every file the manifest declares.

    The shape is a top-level "files" object keyed by role (weights, tokenizer), which is
    what ModelManifest.ixx both reads and writes. An empty result is treated as fatal by
    the caller: every guard in this script is derived from this set, so a manifest that
    yields nothing would validate nothing, upload nothing, and verify nothing -- and
    report success for all three.
    """
    out = {}
    for entry in manifest.get("files", {}).values():
        if "path" in entry:
            out[entry["path"]] = (entry.get("sha256"), entry.get("bytes"))
    return out


def validate(package_dir: Path, manifest: dict) -> list:
    """Check every declared file exists locally and matches its recorded digest.

    A manifest that disagrees with the bytes produces a repository that fails
    verification on every download, so this is a hard gate rather than a warning.
    """
    problems = []
    resolved = []

    declared = declared_files(manifest)

    if not declared:
        problems.append(
            "mila.json declares no files. Nothing would be uploaded and every check "
            "below would pass vacuously."
        )
        return problems, resolved

    # The card is not declared in the manifest, so nothing else would notice it missing, and a
    # new repository would go public with no description of what it holds.
    if not (package_dir / "README.md").is_file():
        problems.append(
            "README.md: no model card in the package directory. Copy "
            "Lib/Tools/ExportArtifact/ModelCards/<name>/README.md into it, or rebuild the "
            "package with --model-card."
        )

    for hub_path, (expected_sha, expected_bytes) in declared.items():
        local = package_dir / hub_path
        if not local.is_file():
            problems.append(f"{hub_path}: declared in mila.json but not in the package directory")
            continue

        actual_bytes = local.stat().st_size
        if expected_bytes is not None and actual_bytes != expected_bytes:
            problems.append(
                f"{hub_path}: manifest says {expected_bytes} bytes, file is {actual_bytes}. "
                f"Re-run ExportArtifact --emit-manifest."
            )
            continue

        print(f"  hashing {hub_path} ({actual_bytes / 1024**3:.2f} GB)...", flush=True)
        actual_sha = sha256_of(local)
        if expected_sha and actual_sha != expected_sha:
            problems.append(
                f"{hub_path}: manifest sha256 {expected_sha[:16]}... but file is "
                f"{actual_sha[:16]}.... Re-run ExportArtifact --emit-manifest."
            )
            continue

        print(f"    ok  sha256 {actual_sha[:16]}...")
        resolved.append((hub_path, local))

    return problems, resolved


def already_current(api: HfApi, repo_id: str, hub_path: str, local: Path) -> bool:
    """True when the Hub already holds this exact content, so the upload can be skipped."""
    try:
        info = api.get_paths_info(repo_id=repo_id, paths=[hub_path], repo_type="model")
    except HfHubHTTPError:
        return False

    if not info:
        return False

    entry = info[0]
    remote_sha = getattr(getattr(entry, "lfs", None), "sha256", None)
    if remote_sha is None:
        return False

    return remote_sha == sha256_of(local)


def version_of(text: str) -> tuple:
    """The (major, minor, patch) of a minimum_mila_version, or None when it states none."""
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    return tuple(int(part or 0) for part in match.groups()) if match else None


def published_text(api: HfApi, repo_id: str, path: str, revision: str) -> str:
    return Path(api.hf_hub_download(repo_id=repo_id, filename=path, revision=revision)).read_text(encoding="utf-8")


def tag_replaced_build(api: HfApi, repo_id: str, manifest: dict, dry_run: bool = False) -> None:
    """Tag the published commit when this package raises the Mila its repository needs.

    ModelDistribution.md, "Newer weights, older Mila". Runs before any upload: once main has moved, an
    older Mila has no build to find until the tag exists. A tag that exists already is left where it is,
    since installed records may name its commit.
    """
    info = api.model_info(repo_id)
    published = {sibling.rfilename for sibling in info.siblings}

    if "mila.json" not in published:
        return

    replaced = version_of(json.loads(published_text(api, repo_id, "mila.json", info.sha)).get("minimum_mila_version"))
    raised = version_of(manifest.get("minimum_mila_version"))

    if replaced is None or raised is None or raised <= replaced:
        return

    tag = f"mila-{replaced[0]}.{replaced[1]}"

    if tag in {existing.name for existing in api.list_repo_refs(repo_id).tags}:
        print(f"  tag     {tag} exists and is left where it is")
        return

    print(f"  tag     {tag} at {info.sha[:12]}, which this build replaces")

    if not dry_run:
        api.create_tag(repo_id=repo_id, tag=tag, revision=info.sha)


def with_successor(manifest_text: str, card: str, successor: str) -> tuple:
    """The manifest and the card naming the model that replaces this one, everything else as it was."""
    manifest = json.loads(manifest_text)
    manifest["superseded_by"] = successor
    name = successor.split("/", 1)[1]
    line = f"> **[{name}](https://huggingface.co/{successor}) replaces this model.**"

    # The card opens with its front matter, which the Hub reads only from the first line of the file.
    front = re.match(r"---\r?\n.*?\r?\n---\r?\n", card, re.DOTALL)
    head, body = (card[:front.end()], card[front.end():]) if front else ("", card)
    body = re.sub(r"\A\s*> \*\*\[[^\n]*\) replaces this model\.\*\*\r?\n", "", body)

    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", f"{head}\n{line}\n\n{body.lstrip()}"


def supersede(api: HfApi, repo_id: str, successor: str, dry_run: bool) -> int:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", successor) or successor == repo_id:
        print(f"--superseded-by takes another model's <owner>/<name>, not '{successor}'", file=sys.stderr)
        return 2

    if not api.repo_exists(repo_id=successor):
        print(f"{successor} is not published, so nothing would be named to install", file=sys.stderr)
        return 2

    sha = api.model_info(repo_id).sha
    manifest, card = with_successor(
        published_text(api, repo_id, "mila.json", sha), published_text(api, repo_id, "README.md", sha), successor)

    if dry_run:
        print(f"Dry run. Would commit to {repo_id}:\n\nmila.json\n{manifest}\nREADME.md begins\n{card[:400]}")
        return 0

    api.create_commit(
        repo_id=repo_id,
        operations=[CommitOperationAdd("mila.json", manifest.encode("utf-8")),
                    CommitOperationAdd("README.md", card.encode("utf-8"))],
        commit_message=f"Name {successor} as this model's replacement",
        parent_commit=sha)
    print(f"{repo_id} names {successor} as its replacement")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?",
                        help="Package directory built by ExportArtifact --package")
    parser.add_argument("--repo", required=True,
                        help="Target repository as <owner>/<name>")
    parser.add_argument("--superseded-by", metavar="REPO",
                        help="Name <owner>/<name> as the model that replaces the one in --repo; takes no package")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and report, upload nothing")
    args = parser.parse_args()

    if (args.package is None) == (args.superseded_by is None):
        parser.error("give a package to publish, or --superseded-by, and not both")

    if args.superseded_by is not None:
        return supersede(HfApi(), args.repo, args.superseded_by, args.dry_run)

    package_dir = args.package.resolve()
    if not package_dir.is_dir():
        sys.exit(f"Not a directory: {package_dir}")

    repo_id = args.repo
    repo_type = "model"

    manifest = load_manifest(package_dir)

    print(f"Publishing {package_dir.name} -> {repo_id}")
    print("\nValidating declared files against mila.json")
    problems, resolved = validate(package_dir, manifest)

    if problems:
        print("\nValidation failed:", file=sys.stderr)
        for problem in problems:
            print(f"  ! {problem}", file=sys.stderr)
        return 2

    # A manifest that declares LICENSE and NOTICE has already put them in `resolved`, digest
    # checked. Uploading them again from the small-file list would be a second round trip for the
    # same bytes, so the declaration wins wherever both describe a file.
    declared_paths = set(declared_files(manifest))

    small_uploads = [
        (name, package_dir / name)
        for name in PACKAGE_FILES
        if (package_dir / name).is_file()
        and name not in declared_paths
    ]

    # NOTICE is absent legitimately for most licenses, so noting it every time would train
    # the reader to skip notes. It is only worth saying when the license asks for one.
    license_id = manifest.get("license", "")
    optional = set() if license_id.startswith("llama") else {"NOTICE"}

    missing_small = [
        n for n in PACKAGE_FILES
        if not (package_dir / n).is_file() and n not in optional
    ]
    for name in missing_small:
        print(f"  note: {name} absent from the package directory, skipping")

    if args.dry_run:
        print("\nDry run. Would upload:")
        for hub_path, local in small_uploads + resolved:
            print(f"  {hub_path:<40} {local}")
        return 0

    api = HfApi()

    try:
        whoami = api.whoami()
    except Exception as error:
        print(f"\nNot authenticated: {error}", file=sys.stderr)
        print("Set HF_TOKEN, or run: hf auth login", file=sys.stderr)
        return 3

    print(f"\nAuthenticated as {whoami.get('name', '<unknown>')}")

    # A repository is created private and published only after verification passes, so a
    # half-uploaded model is never reachable. The window this closes is real: the weights are
    # the last and longest upload, so a public-from-the-start repo advertises a model that
    # cannot be loaded for as long as the transfer takes.
    #
    # Visibility is touched ONLY for a repository this run created. An existing public repo is
    # left alone -- taking a live model private to re-upload one small file would be an outage
    # caused by the tool meant to maintain it.
    created_here = not api.repo_exists(repo_id=repo_id, repo_type=repo_type)

    if created_here:
        print(f"  create  {repo_id} (private until verified)")
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
    else:
        print(f"  exists  {repo_id}")
        tag_replaced_build(api, repo_id, manifest)

    # Small files first: a mistake in them is visible before a long transfer.
    for hub_path, local in small_uploads + resolved:
        if already_current(api, repo_id, hub_path, local):
            print(f"  skip    {hub_path} (already current)")
            continue

        size_gb = local.stat().st_size / 1024**3
        print(f"  upload  {hub_path} ({size_gb:.2f} GB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=hub_path,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"Publish {hub_path}",
        )

    print("\nVerifying the published repository")
    remote = {s.rfilename for s in api.model_info(repo_id, files_metadata=False).siblings}

    expected = {hub_path for hub_path, _ in small_uploads + resolved}
    missing = sorted(expected - remote)

    if missing:
        print("  ! missing from the repository after upload:", file=sys.stderr)
        for name in missing:
            print(f"      {name}", file=sys.stderr)

        if created_here:
            print(f"      {repo_id} stays private; re-run to finish it.", file=sys.stderr)

        return 4

    print(f"  {len(expected)} file(s) present")

    # Only now, with every declared file verified present, does the model become reachable.
    if created_here:
        print(f"  publish {repo_id} (private -> public)")
        api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=False)

    print(f"\nhttps://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
