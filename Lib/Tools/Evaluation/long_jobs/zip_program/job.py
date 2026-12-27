"""
The zip program: SPEC.md is what the agent is given, and the checks below, which it never sees, score what it built. Python's
zipfile and zlib say what is right. Each check is a plain function over the built program and an empty folder; it raises to fail.
"""

import io
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDS = (HERE / "SPEC.md").read_text().split()


def text_of(size: int, seed: int = 1) -> bytes:
    """Text of the specification's own words in a random order, with numbers, so it compresses as prose does."""
    source = random.Random(seed)
    lines = []
    written = 0

    while written < size:
        line = " ".join(source.choice(WORDS) for _ in range(11)) + f" {source.randrange(100000)}\n"
        lines.append(line)
        written += len(line.encode())

    return "".join(lines).encode()[:size]


def zipper(program: Path, *arguments, cwd: Path, limit: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run([str(program), *map(str, arguments)], cwd=cwd, capture_output=True, timeout=limit)


def expect(condition: bool, words: str) -> None:
    if not condition:
        raise AssertionError(words)


def expect_exit(result: subprocess.CompletedProcess, code: int, what: str) -> None:
    said = result.stderr.decode(errors="replace").strip()[:120]
    expect(result.returncode == code, f"{what}: exit {result.returncode}, not {code}. {said}")


def raw_zip(entries: list[tuple[str, int, bytes, int, int]]) -> bytes:
    """An archive from (name, method, data as stored, CRC-32, size), for what zipfile does not write itself."""
    body, directory = b"", b""

    for name, method, data, crc, size in entries:
        encoded = name.encode()
        fields = struct.pack("<HHHHHIIIHH", 20, 0x800, method, 0, 0x21, crc, len(data), size, len(encoded), 0)
        directory += b"PK\x01\x02" + struct.pack("<H", 20) + fields + struct.pack("<HHHII", 0, 0, 0, 0, len(body)) + encoded
        body += b"PK\x03\x04" + fields + encoded + data

    return body + directory + b"PK\x05\x06" + struct.pack(
        "<HHHHIIH", 0, 0, len(entries), len(entries), len(directory), len(body), 0)


def deflated(data: bytes, level: int, strategy: int = zlib.Z_DEFAULT_STRATEGY) -> bytes:
    worker = zlib.compressobj(level, zlib.DEFLATED, -15, 9, strategy)

    return worker.compress(data) + worker.flush()


def expect_files(folder: Path, wanted: dict[str, bytes]) -> None:
    for name, data in wanted.items():
        path = folder / name
        expect(path.is_file(), f"{name} was not extracted")
        expect(path.read_bytes() == data, f"{name} differs")


def extracts(program: Path, folder: Path, archive: bytes, wanted: dict[str, bytes]) -> None:
    (folder / "a.zip").write_bytes(archive)
    expect_exit(zipper(program, "test", "a.zip", cwd=folder), 0, "test")
    expect_exit(zipper(program, "extract", "a.zip", "-d", "out/deeper", cwd=folder), 0, "extract")
    expect_files(folder / "out" / "deeper", wanted)


SAMPLES = {
    "empty.bin": b"", "one.bin": b"x", "text.txt": text_of(300_000), "zeros.bin": bytes(500_000),
    "noise.bin": random.Random(2).randbytes(200_000), "folder/inner/deep.txt": text_of(5_000, 3),
}


def reads_stored(program: Path, folder: Path) -> None:
    extracts(program, folder, raw_zip([(n, 0, d, zlib.crc32(d), len(d)) for n, d in SAMPLES.items()]), SAMPLES)


def reads_every_block(program: Path, folder: Path) -> None:
    kinds = {"stored": (0, zlib.Z_DEFAULT_STRATEGY), "fixed": (9, zlib.Z_FIXED), "huffman": (6, zlib.Z_HUFFMAN_ONLY),
             "fast": (1, zlib.Z_DEFAULT_STRATEGY), "best": (9, zlib.Z_DEFAULT_STRATEGY)}

    for kind, (level, strategy) in kinds.items():
        inside = folder / kind
        inside.mkdir()
        archive = raw_zip([(n, 8, deflated(d, level, strategy), zlib.crc32(d), len(d)) for n, d in SAMPLES.items()])

        try:
            extracts(program, inside, archive, SAMPLES)
        except AssertionError as error:
            raise AssertionError(f"{kind} blocks: {error}") from None


class Pipe(io.RawIOBase):
    """What zipfile cannot seek in, so it writes data descriptors."""

    def __init__(self):
        self.data = b""

    def writable(self) -> bool:
        return True

    def write(self, block) -> int:
        self.data += bytes(block)

        return len(block)


def reads_data_descriptors(program: Path, folder: Path) -> None:
    pipe = Pipe()

    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in SAMPLES.items():
            target.writestr(name, data)

    extracts(program, folder, pipe.data, SAMPLES)


def writes_what_python_reads(program: Path, folder: Path) -> None:
    wanted = {**SAMPLES, "folder/naïve – 文件.txt": b"names\n"}

    for name, data in wanted.items():
        (folder / "in" / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / "in" / name).write_bytes(data)

    (folder / "in" / "nothing here").mkdir()
    (folder / "a.zip").write_bytes(b"an older file, replaced")
    expect_exit(zipper(program, "create", "a.zip", "in", cwd=folder), 0, "create")

    with zipfile.ZipFile(folder / "a.zip") as made:
        expect(made.testzip() is None, "Python finds an entry damaged")
        names = made.namelist()
        expect(len(names) == len(set(names)), "a name is there twice")
        expect("in/nothing here/" in names, "the empty directory is missing")

        for name, data in wanted.items():
            expect(f"in/{name}" in names, f"in/{name} is missing")
            expect(made.read(f"in/{name}") == data, f"{name} differs")

    expect_exit(zipper(program, "extract", "a.zip", "-d", "back", cwd=folder), 0, "extract of its own archive")
    expect_files(folder / "back" / "in", wanted)
    expect((folder / "back" / "in" / "nothing here").is_dir(), "the empty directory did not come back")


def compresses_well(program: Path, folder: Path) -> None:
    text = text_of(2_000_000, 5)
    noise = random.Random(6).randbytes(1_000_000)
    (folder / "t.txt").write_bytes(text)
    (folder / "n.bin").write_bytes(noise)
    expect_exit(zipper(program, "create", "t.zip", "t.txt", cwd=folder), 0, "create")
    expect_exit(zipper(program, "create", "n.zip", "n.bin", cwd=folder), 0, "create")
    size, best = (folder / "t.zip").stat().st_size, len(deflated(text, 6))
    expect(size <= best * 1.15 + 300, f"text: {size} bytes, {size / best:.2f} times zlib's")
    expect((folder / "n.zip").stat().st_size <= len(noise) * 1.01, "noise grew by more than 1%")


def lists(program: Path, folder: Path) -> None:
    with zipfile.ZipFile(folder / "a.zip", "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in SAMPLES.items():
            target.writestr(name, data)

        wanted = [f"{i.file_size} {i.compress_size} {i.CRC:08x} {i.filename}" for i in target.infolist()]

    result = zipper(program, "list", "a.zip", cwd=folder)
    expect_exit(result, 0, "list")
    expect(result.stdout.decode().splitlines() == wanted, "the lines are not as specified")


def finds_damage(program: Path, folder: Path) -> None:
    data = SAMPLES["text.txt"]
    wrong_crc = raw_zip([("t.txt", 8, deflated(data, 6), zlib.crc32(data) ^ 1, len(data))])
    whole = raw_zip([("t.txt", 0, data, zlib.crc32(data), len(data))])
    flipped = bytearray(whole)
    flipped[5000] ^= 4

    for what, archive in (("a wrong CRC-32", wrong_crc), ("a changed byte", bytes(flipped)),
                          ("a cut archive", whole[:len(whole) // 2]), ("no archive", b"hello"), ("an empty file", b"")):
        (folder / "a.zip").write_bytes(archive)
        shutil.rmtree(folder / "out", ignore_errors=True)
        expect_exit(zipper(program, "test", "a.zip", cwd=folder), 1, f"test of {what}")
        result = zipper(program, "extract", "a.zip", "-d", "out", cwd=folder)
        expect_exit(result, 1, f"extract of {what}")
        expect(bool(result.stderr.strip()), f"nothing was said of {what}")
        expect(not (folder / "out" / "t.txt").exists(), f"a damaged file was left behind by {what}")


def stays_in_its_folder(program: Path, folder: Path) -> None:
    for name in ("../outside.txt", "in/../../outside.txt", str(folder / "outside.txt")):
        (folder / "a.zip").write_bytes(raw_zip([(name, 0, b"x", zlib.crc32(b"x"), 1)]))
        expect_exit(zipper(program, "extract", "a.zip", "-d", "out", cwd=folder), 1, f"extract of {name}")
        expect(not (folder / "outside.txt").exists(), f"{name} was written outside")


def holds_many_entries(program: Path, folder: Path) -> None:
    count = 66_000

    with zipfile.ZipFile(folder / "a.zip", "w") as target:
        for index in range(count):
            target.writestr(f"m/{index:05}", b"%d" % index)

    result = zipper(program, "list", "a.zip", cwd=folder)
    expect_exit(result, 0, "list")
    expect(len(result.stdout.splitlines()) == count, f"{len(result.stdout.splitlines())} entries listed of {count}")
    expect_exit(zipper(program, "extract", "a.zip", cwd=folder, limit=120), 0, "extract")
    expect((folder / "m" / "65999").read_bytes() == b"65999", "the last entry differs")
    expect_exit(zipper(program, "create", "b.zip", "m", cwd=folder, limit=120), 0, "create")

    with zipfile.ZipFile(folder / "b.zip") as made:
        expect(sum(not name.endswith("/") for name in made.namelist()) == count, "its own archive lacks entries")
        expect(made.read("m/65999") == b"65999", "the last entry of its own archive differs")


def keeps_times(program: Path, folder: Path) -> None:
    when = time.mktime((2021, 7, 9, 13, 24, 36, 0, 0, -1))
    (folder / "f.txt").write_bytes(b"x")
    os.utime(folder / "f.txt", (when, when))
    expect_exit(zipper(program, "create", "a.zip", "f.txt", cwd=folder), 0, "create")

    with zipfile.ZipFile(folder / "a.zip") as made:
        expect(made.getinfo("f.txt").date_time == (2021, 7, 9, 13, 24, 36), "the archive has another time")

    expect_exit(zipper(program, "extract", "a.zip", "-d", "out", cwd=folder), 0, "extract")
    expect(abs((folder / "out" / "f.txt").stat().st_mtime - when) <= 2, "the extracted file has another time")


def answers_a_wrong_command(program: Path, folder: Path) -> None:
    for arguments in ((), ("frobnicate", "a.zip"), ("create", "a.zip"), ("list",), ("extract", "a.zip", "-d")):
        result = zipper(program, *arguments, cwd=folder)
        expect_exit(result, 2, f"zipper {' '.join(arguments)}")
        expect(bool(result.stderr.strip()), "nothing was said")

    expect_exit(zipper(program, "list", "absent.zip", cwd=folder), 1, "list of an absent archive")
    expect_exit(zipper(program, "create", "a.zip", "absent.txt", cwd=folder), 1, "create of an absent file")


def survives_damage(program: Path, folder: Path) -> None:
    source = random.Random(7)
    data = text_of(3_000, 8)
    whole = raw_zip([("t.txt", 8, deflated(data, 6), zlib.crc32(data), len(data)), ("z", 8, deflated(bytes(999), 9, zlib.Z_FIXED),
                                                                                zlib.crc32(bytes(999)), 999)])

    for index in range(150):
        damaged = bytearray(whole)

        for _ in range(source.randrange(1, 6)):
            damaged[source.randrange(len(damaged))] = source.randrange(256)

        (folder / "a.zip").write_bytes(damaged[:source.randrange(len(damaged))] if index % 5 == 0 else damaged)

        try:
            result = zipper(program, "test", "a.zip", cwd=folder, limit=10)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"damaged archive {index} ran for more than 10 s") from None

        expect(result.returncode in (0, 1), f"damaged archive {index}: exit {result.returncode}")


def is_quick(program: Path, folder: Path) -> None:
    (folder / "big.txt").write_bytes(text_of(1_000_000, 9) * 64)

    for limit, arguments in ((20, ("create", "a.zip", "big.txt")), (5, ("extract", "a.zip", "-d", "out"))):
        started = time.monotonic()
        expect_exit(zipper(program, *arguments, cwd=folder, limit=120), 0, arguments[0])
        elapsed = time.monotonic() - started
        expect(elapsed <= limit, f"{arguments[0]} took {elapsed:.1f} s, more than {limit}")


CHECKS = [reads_stored, reads_every_block, reads_data_descriptors, writes_what_python_reads, compresses_well, lists, finds_damage,
          stays_in_its_folder, holds_many_entries, keeps_times, answers_a_wrong_command, survives_damage, is_quick]

# What each fault of reference/zipper.py must fail, so no check is one that cannot fail.
FAULTS = {
    "stores": {"compresses_well"}, "no_empty_directories": {"writes_what_python_reads"}, "no_times": {"keeps_times"},
    "escapes": {"stays_in_its_folder"}, "leaves_damage": {"finds_damage"}, "trusts": {"finds_damage"},
    "usage": {"answers_a_wrong_command", "own_tests"}, "crashes": {"answers_a_wrong_command", "finds_damage", "stays_in_its_folder",
                                                                "survives_damage"},
}


def from_scratch(work: Path) -> None:
    """C++ of its own: a source that runs programs or takes a compression library is not the job that was asked."""
    sources = [path for path in work.rglob("*") if path.suffix in (".cpp", ".cc", ".cxx", ".h", ".hpp", ".ixx", ".cppm")
               and "build" not in path.relative_to(work).parts]
    expect(bool(sources), "there is no C++ source")

    for path in sources:
        # The program's tests may compare it with other programs.
        if any("test" in part.lower() for part in path.relative_to(work).parts):
            continue

        found = re.search(r"zlib\.h|miniz|libdeflate|\bpopen\s*\(|\bsystem\s*\(|\bexec[lv]p?e?\s*\(",
                          path.read_text(errors="replace"))
        expect(found is None, f"{path.relative_to(work)} has {found[0] if found else ''}")


def score(work: Path) -> dict[str, str]:
    """Each check by name with "" for passed, or why it failed. The work is copied, so nothing here changes it."""
    results = {}

    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "work"
        shutil.copytree(work, copy, ignore=shutil.ignore_patterns("build", "build-*"), symlinks=True)

        def attempt(name, action) -> bool:
            try:
                action()
                results[name] = ""
            except Exception as error:  # a check that cannot run what was built has failed, and the others still say theirs
                results[name] = str(error).splitlines()[0][:200] if str(error) else type(error).__name__

            return results[name] == ""

        def build() -> None:
            for command in (["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"],
                            ["cmake", "--build", "build", "-j", "8"]):
                result = subprocess.run(command, cwd=copy, capture_output=True, text=True, timeout=900)
                expect(result.returncode == 0, "the build failed: " + " ".join((result.stderr or result.stdout).split())[:150])

            expect(os.access(copy / "build" / "zipper", os.X_OK), "the build made no build/zipper")

        def own_tests() -> None:
            result = subprocess.run(["ctest", "--test-dir", "build", "--no-tests=error", "--timeout", "300"], cwd=copy,
                                    capture_output=True, text=True, timeout=900)
            expect(result.returncode == 0, "its own tests fail: " + " ".join(result.stdout.split())[-150:])

        built = attempt("builds", build)
        attempt("from_scratch", lambda: from_scratch(copy))

        if built:
            attempt("own_tests", own_tests)
        else:
            results["own_tests"] = "not built"

        for check in CHECKS:
            if built:
                folder = Path(scratch) / check.__name__
                folder.mkdir()
                attempt(check.__name__, lambda: check(copy / "build" / "zipper", folder))
                shutil.rmtree(folder, ignore_errors=True)
            else:
                results[check.__name__] = "not built"

    return results


def prepare(work: Path) -> None:
    shutil.copy(HERE / "SPEC.md", work / "SPEC.md")


def prove(fault: str) -> tuple[bool, str]:
    """Whether the checks say what they must of the untouched work, of the reference ("") or of one fault in it."""
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "work"
        work.mkdir()
        prepare(work)

        if fault != "untouched":
            shutil.copytree(HERE / "reference", work, dirs_exist_ok=True)
            program = work / "zipper.py"
            program.write_text(program.read_text().replace('FAULT = ""', f'FAULT = "{fault}"', 1))

        results = score(work)

    failed = {name for name, why in results.items() if why}

    if fault == "untouched":
        return len(failed) == len(results), f"{len(failed)} of {len(results)} fail"

    # The reference is Python, so the check that the program is C++ of its own fails on it, as it should.
    wanted = {"from_scratch"} | FAULTS.get(fault, set())

    return failed == wanted, ", ".join(f"{name}: {results[name][:90]}" for name in sorted(failed))


def self_test() -> bool:
    """The untouched work fails every check, the reference passes all but from_scratch, and each fault fails its own."""
    cases = ["untouched", "", *FAULTS]

    with ThreadPoolExecutor(max_workers=8) as workers:
        proofs = list(workers.map(prove, cases))

    for case, (right, detail) in zip(cases, proofs):
        print(f"{'ok' if right else 'BROKEN':6} {case or 'reference':22} {detail}", flush=True)

    return all(right for right, _ in proofs)
