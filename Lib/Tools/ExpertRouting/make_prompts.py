#!/usr/bin/env python3
"""Agentic prompts for mila-expert-routing, tokenized with the checkpoint's own chat template.

Writes one line a prompt: session, role and the token ids, tab separated (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 7: long
reads, tool output, tool calls, summaries, at the template's default thinking). The documents are this repository's own
files, so nothing private is read. Each prompt is cut to leave the reply room under the context.

    python make_prompts.py --tokenizer <dir with tokenizer.json and chat_template.jinja> --out prompts.tsv

--thinking turns thinking on for a template that leaves it off, as Gemma 4's does and Mila Assistant does not.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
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


def function(name: str, description: str, **parameters: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(parameters),
                       "properties": {key: {"type": "string", "description": text} for key, text in parameters.items()}}}}


TOOLS = [
    function("list_files", "List the files of a folder.", folder="The folder, from the project's root."),
    function("read_file", "Read a text file.", path="The file, from the project's root."),
    function("write_file", "Write a text file whole.", path="The file, from the project's root.", text="What it holds."),
    function("search_text", "Find the lines that hold some text.", folder="Where to look.", text="What to find."),
    function("read_page", "Read a web page as text.", address="The page's address."),
]


@dataclass
class Task:
    session: str
    role: str
    messages: list[dict]
    tools: list[dict] | None = None

    # The message whose text is the document, cut to fit.
    document: int = 0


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


def tool_tasks() -> list[Task]:
    """A call to write, and an answer to write from what a call returned."""
    ask = {"role": "user", "content": "Find where the library chooses how many experts a card holds, and explain the rule "
                                       "to me. Save the explanation as notes/experts.md."}
    path = "Lib/Src/Dnn/Components/MixtureOfExperts/MixtureOfExperts.ixx"
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": path}}}]}
    result = {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": read_text(path)}

    return [
        Task("tool_call", "tool-use", [ask], TOOLS),
        Task("tool_answer", "tool-use", [ask, call, result], TOOLS, document=2),
    ]


def tasks(model_config: Path) -> list[Task]:
    documents = [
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

    return [Task(session, role, [{"role": "user", "content": message}]) for session, role, message in documents] + tool_tasks()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=1100, help="most tokens a prompt keeps (default %(default)s)")
    parser.add_argument("--thinking", action="store_true", help="turn thinking on, for a template that leaves it off")
    arguments = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(arguments.tokenizer)
    lines = []

    def template(task: Task, document: str) -> list[int]:
        messages = [dict(message) for message in task.messages]
        messages[task.document]["content"] = document
        thinking = {"enable_thinking": True} if arguments.thinking else {}
        text = tokenizer.apply_chat_template(messages, tools=task.tools, tokenize=False, add_generation_prompt=True, **thinking)

        return tokenizer.encode(text, add_special_tokens=False)

    # The checkpoint's config.json, beside its tokenizer directory: the tool-output task's document.
    model_config = arguments.tokenizer / "config.json"

    if not model_config.exists():
        model_config = arguments.tokenizer.parent / "config.json"

    for task in tasks(model_config):
        # Cut the document, then template it: the template's own tokens and the tools stay whole.
        document = task.messages[task.document]["content"]
        budget = arguments.prompt_tokens - max(40, len(template(task, "")) + 5)
        ids = tokenizer.encode(document, add_special_tokens=False)

        if len(ids) > budget:
            document = tokenizer.decode(ids[:budget]) + "\n[...]"

        prompt = template(task, document)

        lines.append(f"{task.session}\t{task.role}\t{' '.join(str(token) for token in prompt)}")
        print(f"{task.session:<22} {task.role:<12} {len(prompt):>5} tokens")

    arguments.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
