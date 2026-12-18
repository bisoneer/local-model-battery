#!/usr/bin/env python3
"""LiveCodeBench leg (release_v6 lite): generate code per problem, then score with lcb_runner."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from scripts.adapters.lcb_guard import FailureKind, Guard  # noqa: E402
from scripts.adapters.lcb_score import score  # noqa: E402
from scripts.adapters.lcb_store import (  # noqa: E402
    append_record,
    items_sha,
    load_done,
    load_problems,
    partial_path,
    write_aborted,
)
from scripts.lib import harness  # noqa: E402
from scripts.lib.model import ChatResponse, ModelConfig  # noqa: E402

LEG_ID = "lcb"
# Blank on purpose: no path here works on any host but the one that wrote it. The battery's
# own env resolution (LCB_DATA, LCB_SRC, LCB_PYTHON) is how run_battery.py wires this leg up;
# these defaults only matter when the script is invoked directly, outside the orchestrator,
# where an empty value fails as plainly as a stale one would.
DEFAULT_DATA = ""
DEFAULT_SRC = ""
DEFAULT_SCORER_PYTHON = ""
LCB_CAP = 114688
DEFAULT_MAX_HOURS = 8.0
DEFAULT_STALL_MIN = 10
NO_CODE_TAIL_CHARS = 600     # kept on a no-code record so the miss can be diagnosed later
DEFAULT_MAX_FAILURES = 5
DEFAULT_WORKERS = 4
DEFAULT_EXEC_TIMEOUT = 6


@dataclass
class Helpers:
    """The two lcb_runner entry points the generation phase needs."""

    format_prompt: Callable[[dict], list[dict]]
    extract_code: Callable[[str], str]


@dataclass
class LcbArgs(harness.LegArgs):
    """The shared leg flags plus everything this leg needs to find its tooling."""

    src: str = DEFAULT_SRC
    scorer_python: str = DEFAULT_SCORER_PYTHON
    max_hours: float = DEFAULT_MAX_HOURS
    stall_min: int = DEFAULT_STALL_MIN
    max_consecutive_failures: int = DEFAULT_MAX_FAILURES
    workers: int = DEFAULT_WORKERS
    exec_timeout: int = DEFAULT_EXEC_TIMEOUT
    slots: int = 0
    no_guard: bool = False


def parse_args(argv: list[str] | None = None) -> LcbArgs:
    """The shared leg CLI with the standard's cap for this leg as the default."""
    parser = argparse.ArgumentParser(description="LiveCodeBench (release_v6 lite) leg")
    harness.add_leg_args(parser, default_data=os.environ.get("LCB_DATA") or DEFAULT_DATA)
    parser.set_defaults(cap=LCB_CAP)
    parser.add_argument("--src", default=os.environ.get("LCB_SRC") or DEFAULT_SRC,
                        help="LiveCodeBench checkout carrying lcb_runner")
    parser.add_argument("--scorer-python",
                        default=os.environ.get("LCB_PYTHON") or DEFAULT_SCORER_PYTHON,
                        help="interpreter with the scorer's dependencies")
    parser.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    parser.add_argument("--stall-min", type=int, default=DEFAULT_STALL_MIN)
    parser.add_argument("--max-consecutive-failures", type=int, default=DEFAULT_MAX_FAILURES)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--exec-timeout", type=int, default=DEFAULT_EXEC_TIMEOUT)
    parser.add_argument("--slots", type=int, default=0,
                        help="server slots the leg ran against, for the comparability stamp")
    parser.add_argument("--no-guard", action="store_true")
    return LcbArgs(**vars(parser.parse_args(argv)))


class CheckoutImportError(RuntimeError):
    """The interpreter running this leg cannot import the checkout's prompt helpers."""


def load_helpers(src: str) -> Helpers:
    """Import the prompt and extraction helpers from the checkout named by --src.

    Inline imports: the checkout path is a runtime flag, so lcb_runner cannot be imported at
    the top of the file. The prompts module reads its few-shot files by relative path at
    import time, so the import runs from inside the checkout. A missing dependency means the
    leg was launched under an interpreter that does not carry lcb_runner's dependencies, which
    is a setup fault worth naming, not a benchmark failure.
    """
    sys.path.insert(0, src)
    previous = os.getcwd()
    os.chdir(src)
    try:
        from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
        from lcb_runner.lm_styles import LMStyle
        from lcb_runner.prompts.code_generation import format_prompt_generation
        from lcb_runner.utils.extraction_utils import extract_code
    except ImportError as exc:
        raise CheckoutImportError(
            f"{sys.executable} cannot import the checkout's helpers ({exc}); the leg needs an "
            f"interpreter that carries lcb_runner's dependencies, which is what the interpreter "
            f"field on the leg entry in legs.toml declares"
        ) from exc
    finally:
        os.chdir(previous)

    def format_prompt(problem: dict) -> list[dict]:
        return format_prompt_generation(CodeGenerationProblem(**problem), LMStyle.OpenAIChat)

    def extract(content: str) -> str:
        return extract_code(content, LMStyle.OpenAIChat) or ""

    return Helpers(format_prompt=format_prompt, extract_code=extract)


def classify_response(qid: str, response: ChatResponse, helpers: Helpers,
                      tally: harness.Tally) -> tuple[FailureKind, dict]:
    """Account for one response and shape it into a partial record."""
    record = {"question_id": qid, "code": "", "error": None,
              "completion_tokens": response.completion_tokens}
    if not response.ok:
        record["error"] = response.error or f"HTTP {response.status}"
        tally.record(response)
        return FailureKind.ENGINE, record
    record["code"] = helpers.extract_code(response.content)
    tally.record(response, correct=None)
    if record["code"]:
        return FailureKind.NONE, record
    record["error"] = "no code extracted"
    record["finish_reason"] = response.finish_reason
    record["tail"] = (response.content or response.reasoning or "")[-NO_CODE_TAIL_CHARS:]
    tally.failed += 1
    tally.errors.append(f"{qid}: no code extracted")
    return FailureKind.NO_CODE, record


def generate(problems: list[dict], helpers: Helpers, cfg: ModelConfig, args: LcbArgs,
             tally: harness.Tally) -> tuple[dict[str, dict], str | None]:
    """Phase 1: one request per problem, appended to the resumable partial jsonl."""
    done = load_done(partial_path(args))
    guard = None if args.no_guard else Guard(args.max_hours, args.stall_min,
                                             args.max_consecutive_failures)
    started = time.monotonic()
    for problem in problems:
        qid = str(problem["question_id"])
        if qid in done:
            continue
        response = harness.ask(cfg, helpers.format_prompt(problem), args)
        kind, record = classify_response(qid, response, helpers, tally)
        done[qid] = record
        append_record(partial_path(args), record)
        if guard:
            decision = guard.record(kind, time.monotonic())
            if decision.stop:
                write_aborted(args, decision.reason, done, time.monotonic() - started)
                return done, decision.reason
    return done, None


def count_scored(problems: list[dict], passed: dict[str, bool], tally: harness.Tally) -> None:
    """Fold the scorer's verdicts into the tally, in problem order."""
    for problem in problems:
        qid = str(problem["question_id"])
        if qid in passed:
            tally.scored += 1
            tally.correct += int(passed[qid])


def record_outcome(done: dict[str, dict], problem_count: int, stop: str | None,
                   accuracy: float, extra: dict) -> None:
    """Put the generation counters and any guard stop into the extra block."""
    extra["generated"] = len(done)
    extra["ungenerated"] = problem_count - len(done)
    extra["no_code"] = sum(1 for record in done.values() if not record.get("code"))
    extra["pass_at_1"] = round(accuracy, 4)
    if stop:
        extra["aborted"] = True
        extra["abort_reason"] = stop


def run_phases(problems: list[dict], args: LcbArgs, tally: harness.Tally, extra: dict) -> None:
    """Generate, score, and fold both phases into the tally and the extra block."""
    done, stop = generate(problems, load_helpers(args.src), harness.leg_config(args),
                          args, tally)
    # The partial can hold generations from a wider run. They are not this run's problems:
    # they must not be scored, and they must not count as generated.
    wanted = {str(problem["question_id"]) for problem in problems}
    done = {qid: record for qid, record in done.items() if qid in wanted}
    # Cases banked by an earlier process never pass through the tally, so a run that only
    # rescored them reported 0 items and a verdict of "not run" beside a real score. Tokens and
    # seconds stay fresh-only: folding banked tokens in without their time would inflate tok/s.
    tally.items = len(done)
    passed, score_error = score(problems, done, args)
    count_scored(problems, passed, tally)
    if score_error and any(record.get("code") for record in done.values()):
        tally.errors.append(score_error)
        tally.failed += 1
    record_outcome(done, len(problems), stop, tally.accuracy, extra)


def run(args: LcbArgs) -> dict:
    """Run both phases and write the result block."""
    problems = load_problems(args.data, args.limit, args.seed)
    tally = harness.Tally()
    extra: dict = {"slots": args.slots, "items_sha": items_sha(problems)}
    if not problems:
        tally.notes.append(f"no problems in {args.data}")
    else:
        try:
            run_phases(problems, args, tally, extra)
        except CheckoutImportError as exc:
            # Nothing ran, so the verdict is "not run" and it must not read as a model failure.
            tally.errors.append(str(exc))
            extra["wrong_interpreter"] = sys.executable
            extra["reason"] = str(exc)
    return harness.finish(LEG_ID, args, tally, extra=extra)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
