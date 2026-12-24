"""
How each agent is started on one task of the real-world set (run_hermes_tasks.py): its own configuration, its command and
where its final reply is. Every agent runs at its defaults with no approvals asked, under a home made for the run, so nothing
of the user's own setup reaches the model.
"""

import json
import os
import shutil
from pathlib import Path

HERMES_CONFIG = """model:
  default: {model}
  provider: custom
  base_url: {base_url}
  api_key: mila
  api_mode: codex_responses
agent:
  verify_on_stop: false
  max_turns: {max_turns}
"""

CODEX_CONFIG = """model = "{model}"
model_provider = "mila"
{context_window}
[model_providers.mila]
name = "Mila Inference Server"
base_url = "{base_url}"
wire_api = "responses"
env_key = "MILA_API_KEY"
stream_idle_timeout_ms = 600000
"""


def events(transcript: Path) -> list[dict]:
    """The transcript's JSON records, one a line; any other line is left out."""
    records = []

    for line in transcript.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        if isinstance(record, dict):
            records.append(record)

    return records


def result_record(transcript: Path) -> str:
    """The agent's last answer, from the stream's closing result record."""
    reply = ""

    for event in events(transcript):
        if event.get("type") == "result":
            for key in ("result", "text", "content", "response"):
                if isinstance(event.get(key), str):
                    reply = event[key]
                    break

    return reply


class Hermes:
    """Hermes Agent, over the Responses API. The server runs with MILA_PROTOCOL=openai."""

    name = "hermes"

    def __init__(self, args):
        self.args = args
        self.program = args.program or shutil.which("hermes") or "hermes"
        self.home = args.out / "hermes-home"

    def prepare(self) -> None:
        """
        One HERMES_HOME for the run: Hermes installs its runtime into a new home, which is too slow to repeat per task,
        and with only the terminal and file toolsets nothing one task leaves there reaches the next.
        """
        shutil.rmtree(self.home, ignore_errors=True)
        self.home.mkdir(parents=True)
        (self.home / "config.yaml").write_text(HERMES_CONFIG.format(
            model=self.args.model, base_url=self.args.base_url, max_turns=self.args.max_turns))

    def command(self, root: Path) -> list[str]:
        return [self.program, "--yolo", "chat", "--oneshot", "--ignore-rules", "--format", "stream-json",
                "-t", self.args.toolsets, "--max-turns", str(self.args.max_turns),
                "--run-budget", str(self.args.run_budget), "--query-file", str(root / "prompt.txt")]

    def environment(self, root: Path) -> dict[str, str]:
        return dict(os.environ, HERMES_HOME=str(self.home))

    def reply(self, root: Path) -> str:
        return result_record(root / "transcript.jsonl")

    def broken_edits(self, root: Path) -> tuple[int, int] | None:
        """
        (files the agent wrote or patched, how many of them Hermes's lint found a SyntaxError in). A build that drops
        brackets can still pass a task by fixing its own slips, so the count is reported beside the verdict.
        """
        edits = broken = 0

        for event in events(root / "transcript.jsonl"):
            if event.get("name") not in ("write_file", "patch"):
                continue

            if event.get("type") == "tool_use":
                edits += 1
            elif event.get("type") == "tool_result" and "SyntaxError" in str(event.get("output")):
                broken += 1

        return edits, broken


class Codex:
    """Codex CLI, over the Responses API. The server runs with MILA_PROTOCOL=openai."""

    name = "codex"

    def __init__(self, args):
        self.args = args
        self.program = args.program or shutil.which("codex") or "codex"

    def prepare(self) -> None:
        """Each task has a home of its own, written as the task starts."""

    def command(self, root: Path) -> list[str]:
        return [self.program, "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json",
                "-o", str(root / "last_message.txt"), (root / "prompt.txt").read_text()]

    def environment(self, root: Path) -> dict[str, str]:
        home = root / "home"
        home.mkdir()
        window = f"model_context_window = {self.args.context_window}\n" if self.args.context_window else ""
        (home / "config.toml").write_text(CODEX_CONFIG.format(
            model=self.args.model, base_url=self.args.base_url, context_window=window))

        return dict(os.environ, CODEX_HOME=str(home), MILA_API_KEY="mila")

    def reply(self, root: Path) -> str:
        message = root / "last_message.txt"

        return message.read_text(errors="replace") if message.is_file() else ""

    def broken_edits(self, root: Path) -> None:
        return None


class ClaudeCode:
    """Claude Code, over the Messages API. The server runs with MILA_PROTOCOL=anthropic."""

    name = "claude"

    def __init__(self, args):
        self.args = args
        self.program = args.program or shutil.which("claude") or "claude"

    def prepare(self) -> None:
        """Each task has a home of its own, made as the task starts."""

    def command(self, root: Path) -> list[str]:
        return [self.program, "-p", "--model", self.args.model, "--output-format", "stream-json", "--verbose",
                "--dangerously-skip-permissions", (root / "prompt.txt").read_text()]

    def environment(self, root: Path) -> dict[str, str]:
        home = root / "home"
        home.mkdir()
        environment = dict(
            os.environ, CLAUDE_CONFIG_DIR=str(home), ANTHROPIC_API_KEY="mila",
            ANTHROPIC_BASE_URL=self.args.base_url.removesuffix("/v1"),
            # The model its background requests name; the server has one model.
            ANTHROPIC_DEFAULT_HAIKU_MODEL=self.args.model,
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            # A level it chose itself is refused by a template without one (Apps/Server/docs/harnesses.md).
            CLAUDE_CODE_EFFORT_LEVEL="auto")

        if self.args.context_window:
            environment["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(self.args.context_window)

        return environment

    def reply(self, root: Path) -> str:
        return result_record(root / "transcript.jsonl")

    def broken_edits(self, root: Path) -> None:
        return None


AGENTS = {agent.name: agent for agent in (Hermes, Codex, ClaudeCode)}
