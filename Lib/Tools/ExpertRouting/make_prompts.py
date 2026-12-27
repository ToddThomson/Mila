#!/usr/bin/env python3
"""Agentic prompts for mila-expert-routing, tokenized with the checkpoint's own chat template.

Writes one line a prompt: session, role and the token ids, tab separated (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 7: long
reads, tool output, summaries, at the template's default thinking). The documents are this repository's own files, so
nothing private is read. Each prompt is cut to leave the reply room under the context.

    python make_prompts.py --tokenizer <dir with tokenizer.json and chat_template.jinja> --out prompts.tsv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

REPOSITORY = Path(__file__).resolve().parents[3]

# Fictional notes for the summary task; no real person or address.
NOTES = """\
From: build server, 06:10 -- Nightly build of dev passed on Windows; the Linux job timed out after 90 minutes in the
test stage, the third night running. Last green Linux run was Tuesday.
From: calendar, 07:00 -- Design review moved from Thursday to Friday 10:00. Agenda: the expert cache, the format
comparison, the plan for the supervisor model.
From: Sam (contractor), 08:42 -- The quote for the second GPU arrived: delivery in three weeks, price unchanged. Needs
an answer by Monday or the slot is released.
From: disk monitor, 09:15 -- Drive D: is at 81% after last night's conversion. The largest new directory is the
converted 35B checkpoint at 72 GB.
From: issue tracker, 10:03 -- New report: the chat window freezes for several seconds when a very long reply is pasted
into the input. Reporter attached a screen recording. Two other users added "same here".
From: Alex, 11:20 -- Can we move the Friday review to the afternoon? Mornings are bad this week. Also, are the routing
numbers ready, or should we drop that item?
From: build server, 12:30 -- Release candidate packaging succeeded; the macOS notarization step reported a warning
about an unsigned helper binary.
From: power utility, 13:05 -- Planned outage on the 28th from 01:00 to 04:00. Machines on the circuit will lose power.
"""


def read_text(relative: str) -> str:
    return (REPOSITORY / relative).read_text(encoding="utf-8", errors="replace")


def file_listing(relative: str) -> str:
    root = REPOSITORY / relative
    lines = []

    for directory, _subdirectories, files in sorted(os.walk(root)):
        for name in sorted(files):
            path = Path(directory) / name
            lines.append(f"{path.stat().st_size:>10}  {path.relative_to(REPOSITORY).as_posix()}")

    return "\n".join(lines)


def tasks(model_config: Path) -> list[tuple[str, str, str]]:
    """(session, role, the user's message before the document is cut to fit)."""
    return [
        ("read_spec_cache", "long-read",
         "Read this design document and tell me the three decisions that matter most for performance, and what is "
         "still open.\n\n" + read_text("Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md")),
        ("read_spec_attention", "long-read",
         "Explain this specification to a new engineer in a few paragraphs: what the model does differently and why it "
         "is hard to build.\n\n" + read_text("Specifications/Dnn/Models/Qwen4/Qwen4.md")),
        ("tool_listing", "tool-output",
         "A tool returned this file listing of a library's source tree. Which parts are largest, and what does the "
         "layout suggest about how the library is organised?\n\n" + file_listing("Lib/Src/Dnn/Components")),
        ("tool_config", "tool-output",
         "A tool returned this model configuration. Summarise the architecture it describes and flag anything "
         "unusual.\n\n" + json.dumps(json.loads(model_config.read_text(encoding="utf-8")), indent=1)),
        ("summary_notes", "summary",
         "Here are this morning's notifications. Give me a short summary, what needs an answer today, and a "
         "suggested order.\n\n" + NOTES),
        ("code_router", "code",
         "Review this C++ component. Explain what it does, then list any correctness risks you see.\n\n"
         + read_text("Lib/Src/Dnn/Components/MixtureOfExperts/Router.ixx")),
        ("code_report", "code",
         "Explain what this Python tool computes and how its cache policies differ.\n\n"
         + read_text("Lib/Tools/ExpertRouting/expert_cache_report.py")),
        ("plan_week", "planning",
         "Using these notes, draft a plan for the rest of the week with priorities and the reason for each.\n\n"
         + NOTES),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=1100, help="most tokens a prompt keeps (default %(default)s)")
    arguments = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(arguments.tokenizer)
    lines = []

    # The checkpoint's config.json, beside its tokenizer directory: the tool-output task's document.
    model_config = arguments.tokenizer / "config.json"

    if not model_config.exists():
        model_config = arguments.tokenizer.parent / "config.json"

    for session, role, message in tasks(model_config):
        # Cut the message, then template it: the template's own tokens stay whole.
        budget = arguments.prompt_tokens - 40
        ids = tokenizer.encode(message, add_special_tokens=False)

        if len(ids) > budget:
            message = tokenizer.decode(ids[:budget]) + "\n[...]"

        text = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                             add_generation_prompt=True)
        prompt = tokenizer.encode(text, add_special_tokens=False)

        lines.append(f"{session}\t{role}\t{' '.join(str(token) for token in prompt)}")
        print(f"{session:<22} {role:<12} {len(prompt):>5} tokens")

    arguments.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
