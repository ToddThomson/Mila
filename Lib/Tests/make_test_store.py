"""Makes Data/TestStore, the model store MilaTests reads, from the packages and weights already under Data.

Every large file is a hard link, so the store takes no space of its own. MilaTests uses it whenever it exists and
MILA_CACHE_DIR is not set. Run it again after a package in Data/Hub or the Llama weights change; what is missing is named
and left out, and its tests skip.

usage: python Lib/Tests/make_test_store.py
"""

import hashlib
import json
import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "Data"
STORE = DATA / "TestStore"

HUB_PACKAGES = ["gemma-4-12b-it-q4_0", "gemma-4-26b-a4b-it-q4_0", "qwen4-35b-a3b-q4_0-q8_0", "qwen3.8-27b-fp4-cb3"]

# Weights that are in no package of the local hub: a manifest of the test store's own, never a published one.
LLAMA = DATA / "Models" / "LLaMa"
LLAMA_MODELS = [
    ("Llama-3.1-8B-Instruct-q4_0", "3.1", "q4_0", "q4_0", "llama31_8b_instruct_q4_0.safetensors"),
    ("Llama-3.2-3B-Instruct-fp8", "3.2", "fp8", "per_channel_fp8_e4m3", "llama32_3b_instruct_fp8.safetensors"),
]


def described(path):
    with open(path, "rb") as file:
        return {"path": path.name, "sha256": hashlib.file_digest(file, "sha256").hexdigest(), "bytes": path.stat().st_size}


def llama_manifest(name, version, variant, scheme, weights):
    return {
        "manifest_version": 1,
        "name": name,
        "architecture": "llama",
        "architecture_version": version,
        "variant": variant,
        "weight_quantization": scheme,
        "minimum_mila_version": "0.21.0",
        "base_model": f"meta-llama/{name.rsplit('-', 1)[0]}",
        "license": f"llama{version}",
        "instruct": True,
        "files": {"weights": described(LLAMA / weights), "tokenizer": described(LLAMA / "llama32_tokenizer.bin")},
    }


def install(manifest, folder):
    for entry in manifest["files"].values():
        source, blob = folder / entry["path"], STORE / "blobs" / f"sha256-{entry['sha256']}"

        if source.stat().st_size != entry["bytes"]:
            raise SystemExit(f"{source} is not the size its manifest says")

        # A file written again under the same name is a new file, so an old link is replaced rather than trusted.
        if blob.exists() and not blob.samefile(source):
            blob.unlink()

        if not blob.exists():
            os.link(source, blob)

    installed = {"hub": "", "owner": "", "repository": "", "revision": "", "installed_at": "2027-01-02T00:00:00Z"}
    record = STORE / "models" / f"{manifest['name'].lower()}.json"
    record.write_text(json.dumps({**manifest, "installed": installed}, indent=2), encoding="utf-8")
    print(f"  {manifest['name']}")

    return {record.name}, {f"sha256-{entry['sha256']}" for entry in manifest["files"].values()}


def main():
    for folder in ("models", "blobs"):
        (STORE / folder).mkdir(parents=True, exist_ok=True)

    records, blobs = set(), set()
    print(f"{STORE}:")

    for name in HUB_PACKAGES:
        folder = DATA / "Hub" / name

        if not (folder / "mila.json").exists():
            print(f"  left out, not in Data/Hub: {name}")
            continue

        made = install(json.loads((folder / "mila.json").read_text(encoding="utf-8")), folder)
        records |= made[0]
        blobs |= made[1]

    for model in LLAMA_MODELS:
        if not (LLAMA / model[-1]).exists():
            print(f"  left out, no weights at {LLAMA / model[-1]}: {model[0]}")
            continue

        made = install(llama_manifest(*model), LLAMA)
        records |= made[0]
        blobs |= made[1]

    # A link left behind would keep a replaced package's weights on the disk.
    for folder, kept in (("models", records), ("blobs", blobs)):
        for path in (STORE / folder).iterdir():
            if path.name not in kept:
                path.unlink()


if __name__ == "__main__":
    main()
