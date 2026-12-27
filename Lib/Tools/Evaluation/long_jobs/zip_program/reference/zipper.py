#!/usr/bin/env python3
"""The reference for the hidden checks. FAULT names one thing it does wrong, so that each check can be seen to fail."""

import os
import sys
import time
import zipfile
import zlib
from pathlib import Path

FAULT = ""


def entries(path: Path):
    yield path

    if path.is_dir():
        for child in sorted(path.iterdir()):
            yield from entries(child)


def create(archive: str, paths: list[str]) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for path in paths:
            for entry in entries(Path(path)):
                if FAULT == "no_empty_directories" and entry.is_dir():
                    continue

                data = b"" if entry.is_dir() else entry.read_bytes()
                name = f"{entry}/" if entry.is_dir() else str(entry)
                when = (1980, 1, 1, 0, 0, 0) if FAULT == "no_times" else time.localtime(entry.stat().st_mtime)[:6]
                info = zipfile.ZipInfo(name, when)
                smaller = len(zlib.compress(data, 6)) < len(data) and FAULT != "stores"
                info.compress_type = zipfile.ZIP_DEFLATED if smaller else zipfile.ZIP_STORED
                target.writestr(info, data)


def extract(archive: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            if FAULT != "escapes" and (info.filename.startswith("/") or ".." in info.filename.split("/")):
                raise ValueError(f"{info.filename} is outside the directory")

            target = directory / info.filename

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)

            if FAULT == "leaves_damage":
                target.write_bytes(b"")

            target.write_bytes(source.read(info))
            when = time.mktime((*info.date_time, 0, 0, -1))
            os.utime(target, (when, when))


def main(arguments: list[str]) -> int:
    if len(arguments) >= 3 and arguments[0] == "create":
        create(arguments[1], arguments[2:])
    elif len(arguments) == 2 and arguments[0] in ("list", "test"):
        with zipfile.ZipFile(arguments[1]) as source:
            for info in source.infolist():
                if arguments[0] == "list":
                    print(info.file_size, info.compress_size, f"{info.CRC:08x}", info.filename)
                elif FAULT != "trusts":
                    source.read(info)
    elif len(arguments) in (2, 4) and arguments[0] == "extract" and arguments[2:3] in ([], ["-d"]):
        extract(arguments[1], Path(arguments[3] if len(arguments) == 4 else "."))
    else:
        print("usage: zipper create|list|test|extract ARCHIVE ...", file=sys.stderr)
        return 1 if FAULT == "usage" else 2

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as error:
        print(f"zipper: {error}".splitlines()[0], file=sys.stderr)

        if FAULT == "crashes":
            os.abort()

        sys.exit(1)
