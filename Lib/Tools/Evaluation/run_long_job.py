"""
One long job, done by an agent over a model the inference server is serving, in one of two ways
(Specifications/Apps/Assistant/AssistantMasterSession.md 4.4):

    whole   one conversation, given the job and left to finish it
    steps   a conversation that writes a plan, then a new conversation for each step, which is given the plan and the notes of
            the steps before it; a step is done when its own check passes

The agent is Hermes Agent, Codex or Claude Code at its defaults (task_agents.py). The job's own checks score what is left at the
end, and the agent never sees them. Run inside WSL, with the output on the Linux filesystem.

    python3 run_long_job.py --self-test
    python3 run_long_job.py --way steps --model qwen4-35b-a3b-q4_0-q8_0 --out ~/long-runs/first
    python3 run_long_job.py --way steps --model ... --out ... --stop-after 1    # the plan and one step; run again to go on

A run stopped at any moment goes on when it is started again with the same --out: finished steps stand, and the one cut off is
done again from the files it began with.
"""

import argparse
import importlib
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from run_hermes_tasks import run_agent
from task_agents import AGENTS

PLAN = Path("plan") / "plan.json"
NOTES = Path("plan") / "notes"
MOST_STEPS = 40

WHOLE = """You are working in the current directory. Do the whole of the job described in SPEC.md there, with the tools you have.
Work until all of it is done and you have checked it yourself. Nobody is there to answer questions.
"""

PLANNING = """You are working in the current directory. SPEC.md there describes a job. Do not start on the job. Write the plan for it,
to the file plan/plan.json, and nothing else.

The plan is a JSON list of steps in order. Each step is an object with:
- "title": a few words
- "goal": what is true when the step is done
- "check": one shell command, run from this directory, that exits 0 only when the step is done
- "needs": a list of the numbers of the earlier steps, counted from 1, whose results this step uses; empty when it uses none

A step is the smallest piece of work whose result can be checked. Each step will be done by someone new, who sees SPEC.md, the
files, the plan and the notes left by the steps before it, and nothing else. When the last step is done the whole job is done.
"""

STEP = """You are working in the current directory. SPEC.md there describes a job, which is done in steps. Do step {number} of the plan
below, and only that step. Nobody is there to answer questions.

The plan:
{plan}

What the finished steps left for you:
{notes}

Your step is {number}, {title}.
Goal: {goal}
It is done when this command, run from this directory, exits 0: {check}

Before you end:
- Write {note} for the people doing the later steps: what you did, what you found out, and what they need to know. At most 200
  words, and nothing they can read in the files themselves.
- If what you found makes a later step wrong, correct that step in {plan_file}. Leave the finished steps and your own as they are.
"""

RETRY = """
This step was tried before and its check did not pass. The files are as that try left them. The command exited {code} and said:
{said}
"""


class PlanError(Exception):
    """Why a plan cannot be followed, in words for the one who writes it again."""


def read_plan(path: Path) -> list[dict]:
    try:
        steps = json.loads(path.read_text())
    except FileNotFoundError:
        raise PlanError(f"there is no {PLAN}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise PlanError(f"{PLAN} is not JSON: {error}") from None

    if not isinstance(steps, list) or not 2 <= len(steps) <= MOST_STEPS:
        raise PlanError(f"{PLAN} must be a list of 2 to {MOST_STEPS} steps")

    for number, step in enumerate(steps, 1):
        if not isinstance(step, dict) or any(not isinstance(step.get(key), str) or not step[key].strip()
                                             for key in ("title", "goal", "check")):
            raise PlanError(f"step {number} needs a title, a goal and a check, each a string")

        needs = step.get("needs")

        if not isinstance(needs, list) or any(type(need) is not int or not 1 <= need < number for need in needs):
            raise PlanError(f"step {number}: needs must be a list of the numbers of earlier steps")

    return steps


def shell(command: str, work: Path, limit: float) -> tuple[int | str, str]:
    """How a check ended and the end of what it said. Past the limit everything it started is ended with it."""
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(["bash", "-c", command], cwd=work, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                   start_new_session=True)

        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = "timeout"

        output.seek(0)

        return code, output.read().decode(errors="replace")[-3000:].strip()


class LongJob:
    """One run of one job: its files, their history, what has been done and what each conversation took."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.job = importlib.import_module(f"long_jobs.{args.job}.job")
        self.out = args.out
        self.work = self.out / "work"
        self.state_file = self.out / "state.json"
        self.agent = AGENTS[args.agent](args)
        settings = {"job": args.job, "way": args.way, "agent": args.agent, "model": args.model}

        if self.state_file.is_file():
            self.state = json.loads(self.state_file.read_text())

            if self.state["settings"] != settings:
                raise SystemExit(f"{self.out} holds another run: {self.state['settings']}")

            # Whatever was under way when the run stopped is undone: its files go back to the last version kept.
            self.git("reset", "--hard", "--quiet")
            self.git("clean", "-fdq")
        else:
            self.work.mkdir(parents=True)
            self.job.prepare(self.work)
            self.state = {"settings": settings, "plan": [], "done": 0, "finished": False, "conversations": [], "checks": []}
            self.git("init", "--quiet")
            self.keep("the job")
            self.save()

        self.agent.prepare()

    def git(self, *arguments: str) -> None:
        """The history is kept outside the work, where the agent does not see it and cannot spoil it."""
        subprocess.run(["git", f"--git-dir={self.out / 'history'}", f"--work-tree={self.work}", "-c", "user.name=run",
                        "-c", "user.email=run@localhost", "-c", "core.excludesFile=", *arguments], cwd=self.work, check=True)

    def keep(self, what: str) -> None:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "-m", what)

    def save(self) -> None:
        """Written whole under another name first, so a run stopped here still has a state to go on from."""
        fresh = self.state_file.with_suffix(".new")
        fresh.write_text(json.dumps(self.state, indent=1))
        fresh.replace(self.state_file)

    def spent(self) -> float:
        return sum(conversation["seconds"] for conversation in self.state["conversations"])

    def converse(self, name: str, prompt: str) -> None:
        """One new conversation, to its end."""
        left = self.args.run_budget - self.spent()

        if left < 60:
            raise SystemExit(f"the {self.args.run_budget} s are spent; the run can go on with a larger --run-budget")

        # A number for each folder, since one cut off before leaves its own behind.
        number = 1 + sum(1 for _ in (self.out / "conversations").glob("*"))
        root = self.out / "conversations" / f"{number:02}-{name}"
        root.mkdir(parents=True)
        (root / "prompt.txt").write_text(prompt)
        limit = min(left, self.args.conversation_budget) if self.args.way == "steps" else left
        started = time.monotonic()
        code = run_agent(self.agent.command(root), self.work, self.agent.environment(root), root, limit)
        seconds = round(time.monotonic() - started, 1)
        (root / "reply.txt").write_text(self.agent.reply(root))
        self.state["conversations"].append({"name": root.name, "seconds": seconds, "exit": code})
        self.save()
        print(f"{root.name:34} {seconds:>7.1f} s  exit {code}", flush=True)

    def make_plan(self) -> None:
        prompt = PLANNING

        for _ in range(self.args.tries):
            self.converse("plan", prompt)

            try:
                self.state["plan"] = read_plan(self.work / PLAN)
            except PlanError as error:
                prompt = f"{PLANNING}\nThe plan there now cannot be followed: {error}. Correct it.\n"
                continue

            self.keep("the plan")
            self.save()

            for number, step in enumerate(self.state["plan"], 1):
                print(f"  {number:2} {step['title']}  needs {step['needs']}  check: {step['check'][:90]}", flush=True)

            return

        raise SystemExit("no plan that can be followed")

    def step_prompt(self, number: int) -> str:
        step = self.state["plan"][number - 1]
        plan = "\n".join(f"{at}. [{'done' if at < number else 'yours' if at == number else 'later'}] {each['title']}: {each['goal']}"
                         for at, each in enumerate(self.state["plan"], 1))
        notes = []

        for at in range(1, number):
            note = self.work / NOTES / f"{at:02}.md"
            notes.append(f"Step {at}: {note.read_text(errors='replace').strip() if note.is_file() else '(it left no note)'}")

        return STEP.format(number=number, plan=plan, notes="\n\n".join(notes) or "Nothing yet: this is the first step.",
                           title=step["title"], goal=step["goal"], check=step["check"], note=NOTES / f"{number:02}.md",
                           plan_file=PLAN)

    def do_step(self, number: int) -> bool:
        step = self.state["plan"][number - 1]
        prompt = self.step_prompt(number)
        before, _ = shell(step["check"], self.work, self.args.check_limit)
        record = {"step": number, "title": step["title"], "passed_before_it_began": before == 0, "tries": []}
        self.state["checks"].append(record)
        retry = ""

        for _ in range(self.args.tries):
            self.converse(f"step-{number:02}", prompt + retry)
            started = time.monotonic()
            code, said = shell(step["check"], self.work, self.args.check_limit)
            record["tries"].append({"exit": code, "seconds": round(time.monotonic() - started, 1)})

            if code == 0:
                self.finish_step(number, record)

                return True

            retry = RETRY.format(code=code, said=said or "(nothing)")
            print(f"  step {number}: its check exited {code}", flush=True)

        return False

    def finish_step(self, number: int, record: dict) -> None:
        """The step's note and what it made of the later steps are taken; the steps up to it stand as they were."""
        note = self.work / NOTES / f"{number:02}.md"
        record["note_words"] = len(note.read_text(errors="replace").split()) if note.is_file() else 0

        try:
            changed = self.state["plan"][:number] + read_plan(self.work / PLAN)[number:]
            record["plan_changed"] = changed != self.state["plan"]
            self.state["plan"] = changed
        except PlanError as error:
            record["plan_refused"] = str(error)

        (self.work / PLAN).parent.mkdir(exist_ok=True)
        (self.work / PLAN).write_text(json.dumps(self.state["plan"], indent=2, ensure_ascii=False) + "\n")
        self.keep(f"step {number}: {record['title']}")
        self.state["done"] = number
        self.save()

    def run(self) -> None:
        if self.args.way == "whole":
            if not self.state["finished"]:
                self.converse("whole", WHOLE)
        else:
            if not self.state["plan"]:
                self.make_plan()

            this_time = 0

            while self.state["done"] < len(self.state["plan"]):
                if self.args.stop_after is not None and this_time >= self.args.stop_after:
                    print(f"stopped after {self.state['done']} of {len(self.state['plan'])} steps; run again to go on")

                    return

                if not self.do_step(self.state["done"] + 1):
                    print(f"step {self.state['done'] + 1} did not pass its check in {self.args.tries} tries; the run ends here")

                    break

                this_time += 1

        self.keep("the end")
        self.state["finished"] = True
        self.state["score"] = self.job.score(self.work)
        self.save()
        failed = {name: why for name, why in self.state["score"].items() if why}

        for name, why in failed.items():
            print(f"  fail {name}: {why}")

        print(f"{self.args.way}: {len(self.state['score']) - len(failed)} of {len(self.state['score'])} checks passed, "
              f"{len(self.state['conversations'])} conversations, {self.spent() / 60:.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="prove the job's checks, then exit")
    parser.add_argument("--job", default="zip_program", help="a folder of long_jobs/")
    parser.add_argument("--way", choices=("whole", "steps"), default="steps")
    parser.add_argument("--agent", choices=sorted(AGENTS), default="hermes")
    parser.add_argument("--model", help="the store name the server is serving")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--out", type=Path, help="the run's folder, on the Linux filesystem")
    parser.add_argument("--stop-after", type=int, help="this many steps now, the rest when run again")
    parser.add_argument("--tries", type=int, default=3, help="conversations a step, or the plan, may take")
    parser.add_argument("--run-budget", type=int, default=4 * 3600, help="seconds of conversation for the whole job")
    parser.add_argument("--conversation-budget", type=int, default=3600, help="seconds one step's conversation may take")
    parser.add_argument("--check-limit", type=int, default=900, help="seconds a step's check may take")
    parser.add_argument("--context-window", type=int,
                        help="the served context, told to Codex and Claude Code, which do not read it from the server")
    parser.add_argument("--max-turns", type=int, default=1000, help="Hermes only")
    parser.add_argument("--toolsets", default="terminal,file", help="Hermes only")
    parser.add_argument("--program", help="the agent's executable, when it is not on PATH")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(0 if importlib.import_module(f"long_jobs.{args.job}.job").self_test() else 1)

    if not args.model or not args.out:
        parser.error("--model and --out are needed for a run")

    # A run told to stop unwinds, so the agent under way is ended with it.
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    LongJob(args).run()


if __name__ == "__main__":
    main()
