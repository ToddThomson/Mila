"""
The Hermes real-world task set (ModelEval.md Phase 8) against a model the inference server is serving.

Each task starts from a fresh workdir, the agent -- Hermes Agent, Codex or Claude Code -- runs it once under a home made
fresh for the run, with no memory, skills, persona or rules carried in from the user's, and the task's check scores the
workdir and the agent's final reply. The model is run at its defaults: no sampling knob and no reasoning level is chosen here.

`--self-test` proves every check before any run counts: it must fail on the untouched workdir and pass on the
task's reference solution. Run inside WSL, where the agents are installed, with workdirs on the Linux filesystem.

    python3 run_hermes_tasks.py --self-test
    python3 run_hermes_tasks.py --model Qwen3.8-27B-cb2-3-refit --out ~/hermes-runs/refit --short
    python3 run_hermes_tasks.py --agent claude --model qwen4-35b-a3b-q4_0 --context-window 262144 --out ~/agent-runs/claude
"""

import argparse
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hermes_tasks.common import PREAMBLE, Task  # noqa: E402
from task_agents import AGENTS  # noqa: E402

TASKS_DIRECTORY = Path(__file__).resolve().parent / "hermes_tasks"


def all_tasks() -> list[Task]:
    tasks = []

    for directory in sorted(TASKS_DIRECTORY.iterdir()):
        if directory.is_dir() and (directory / "task.py").is_file():
            tasks.append(importlib.import_module(f"hermes_tasks.{directory.name}.task").TASK)

    return tasks


def chosen(tasks: list[Task], names: list[str] | None, short: bool) -> list[Task]:
    if names:
        unknown = set(names) - {task.name for task in tasks}

        if unknown:
            raise SystemExit(f"no such task: {', '.join(sorted(unknown))}")

        return [task for task in tasks if task.name in names]

    return [task for task in tasks if task.short] if short else tasks


def self_test(tasks: list[Task]) -> bool:
    """Every check fails on the task as given and passes on its reference solution."""
    sound = True

    for task in tasks:
        with tempfile.TemporaryDirectory() as scratch:
            untouched = Path(scratch) / "untouched"
            untouched.mkdir()
            task.build(untouched)
            fails_untouched, untouched_detail = task.check(untouched, "")

            solved = Path(scratch) / "solved"
            solved.mkdir()
            task.build(solved)
            reply = task.solve(solved)
            passes_solved, solved_detail = task.check(solved, reply)

        verdict = "ok" if (not fails_untouched and passes_solved) else "BROKEN"
        sound &= verdict == "ok"
        print(f"{verdict:6} {task.name:32} untouched: {fails_untouched} ({untouched_detail[:70]}) | "
              f"solved: {passes_solved} ({solved_detail[:70]})")

    return sound


def run_agent(command: list[str], workdir: Path, environment: dict[str, str], root: Path, limit: float) -> int | str:
    """The agent's exit code, or "timeout". Past the limit everything it started is ended with it."""
    with (root / "transcript.jsonl").open("w") as stdout, (root / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(command, cwd=workdir, env=environment, stdin=subprocess.DEVNULL, stdout=stdout,
                                   stderr=stderr, start_new_session=True)

        try:
            return process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

            return "timeout"
        except BaseException:
            # The run itself is stopping, and the agent has a session of its own that would outlive it.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

            raise


def run_task(task: Task, agent, args: argparse.Namespace) -> dict:
    root = args.out / task.name
    shutil.rmtree(root, ignore_errors=True)
    workdir = root / "work"
    workdir.mkdir(parents=True)

    task.build(workdir)
    (root / "prompt.txt").write_text(PREAMBLE + task.prompt)
    command, environment = agent.command(root), agent.environment(root)

    # Hermes ends itself at the budget and says so; the others are ended here.
    limit = args.run_budget + (120 if agent.name == "hermes" else 0)
    started = time.monotonic()
    exit_code = run_agent(command, workdir, environment, root, limit)
    elapsed = time.monotonic() - started

    reply = agent.reply(root)
    (root / "reply.txt").write_text(reply)

    try:
        passed, detail = task.check(workdir, reply)
    except Exception as error:  # a check that cannot read what the agent left is a failed task, not a crash
        passed, detail = False, f"check raised {type(error).__name__}: {error}"

    result = {"task": task.name, "category": task.category, "passed": passed, "detail": detail,
              "exit_code": exit_code, "seconds": round(elapsed, 1)}
    counted = agent.broken_edits(root)

    if counted is not None:
        result["edits"], result["broken_edits"] = counted

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="prove every check, then exit")
    parser.add_argument("--agent", choices=sorted(AGENTS), default="hermes")
    parser.add_argument("--model", help="the store name the server is serving")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--out", type=Path, help="results directory, on the Linux filesystem")
    parser.add_argument("--short", action="store_true", help="one task a category")
    parser.add_argument("--tasks", nargs="*", help="these tasks only")
    parser.add_argument("--run-budget", type=int, default=1200, help="wall-clock seconds a task may take")
    parser.add_argument("--context-window", type=int,
                        help="the served context, told to Codex and Claude Code, which do not read it from the server")
    parser.add_argument("--max-turns", type=int, default=90, help="Hermes only")
    parser.add_argument("--toolsets", default="terminal,file", help="Hermes only")
    parser.add_argument("--program", help="the agent's executable, when it is not on PATH")
    args = parser.parse_args()

    tasks = chosen(all_tasks(), args.tasks, args.short)

    if args.self_test:
        raise SystemExit(0 if self_test(tasks) else 1)

    if not args.model or not args.out:
        parser.error("--model and --out are needed for a run")

    args.out = args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    agent = AGENTS[args.agent](args)
    agent.prepare()

    for task in tasks:
        result = run_task(task, agent, args)
        results.append(result)
        edits = f"edits {result['broken_edits']}/{result['edits']} broken  " if "edits" in result else ""
        print(f"{'PASS' if result['passed'] else 'fail'}  {task.name:32} {result['seconds']:>7.1f} s  "
              f"exit {result['exit_code']}  {edits}{result['detail'][:80]}", flush=True)

        with (args.out / "results.jsonl").open("a") as log:
            log.write(json.dumps({"agent": agent.name, "model": args.model, **result}) + "\n")

    passed = sum(result["passed"] for result in results)
    summary = f"{passed}/{len(results)} passed, {sum(result['seconds'] for result in results) / 60:.1f} min"
    counted = [result for result in results if "edits" in result]

    if counted:
        summary += (f", {sum(result['broken_edits'] for result in counted)}/"
                    f"{sum(result['edits'] for result in counted)} edits broken")

    print(summary)


if __name__ == "__main__":
    main()
