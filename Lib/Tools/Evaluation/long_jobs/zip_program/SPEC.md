# zipper: a command-line zip program

Write `zipper` in C++20, with the C++ standard library alone. It implements the zip format and deflate itself: no zlib or other
compression library, and no other program run from it. It is built on Linux with CMake and g++.

## Building and testing

- `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and `cmake --build build` make `build/zipper`.
- `ctest --test-dir build` runs its tests, and they pass. Each part of the program has tests.

## Commands

    zipper create ARCHIVE PATH...
    zipper list ARCHIVE
    zipper test ARCHIVE
    zipper extract ARCHIVE [-d DIRECTORY]

**create** writes a new archive, replacing one already there.
- Each PATH is a file or a directory, relative to the current directory. A directory is added with everything under it, empty
  directories included.
- Names in the archive are the paths as given, with `/` between parts. A directory's name ends in `/`. Names are UTF-8 and are
  marked as UTF-8 when they are not plain ASCII.
- An entry is deflated, or stored when deflate would not make it smaller.
- On ordinary text the archive is at most 15% larger than one made by zlib at level 6. On data that does not compress it is at
  most 1% larger than the data.
- Each entry records the file's modification time.

**list** prints one line for each entry, in the archive's order: the size, the compressed size, the CRC-32 as eight lowercase
hexadecimal digits, and the name, with one space between them.

**test** reads every entry and compares its size and CRC-32. It writes no files.

**extract** writes every entry under DIRECTORY, or the current directory. It makes the directories it needs, DIRECTORY included,
and sets each file's modification time.
- An entry whose name is absolute, or would land outside DIRECTORY, is never written, and the command fails.
- A file whose data turns out to be damaged is not left behind.

## What it reads

- Stored and deflated entries, with every kind of deflate block.
- Entries whose sizes and CRC-32 follow their data (data descriptors), as programs that write to a pipe make them.
- Archives with more than 65,535 entries (zip64). `create` writes these too.

## Behaviour

- Exit code 0 when all is well, 1 when an archive is damaged or a file cannot be read or written, and 2 when the command line is
  wrong. Every failure prints one line to standard error.
- No input makes it crash or run for ever, however damaged.
- 64 MB of text is created in at most 20 seconds and extracted in at most 5.
