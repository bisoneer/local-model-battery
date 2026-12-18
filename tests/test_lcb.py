"""The LiveCodeBench adapter: both phases, resume, the guard and the result block."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from scripts.adapters import lcb, lcb_score, lcb_worker
from scripts.adapters.lcb_guard import FailureKind, Guard
from tests.stub_json import JsonStub, completion

PROBLEMS = [{"question_id": "q1", "question_content": "sum two numbers"},
            {"question_id": "q2", "question_content": "sort a list"}]

FAKE_SCORER = """#!/usr/bin/env python3
import json, sys
payload = json.load(open(sys.argv[2]))
detail = {str(i): 1.0 if "PASS_ME" in gen[0] else 0.0
          for i, gen in enumerate(payload["generations"])}
json.dump({"pass@1": sum(detail.values()) / len(detail), "detail": detail},
          open(sys.argv[3], "w"))
"""


def fake_extract(content: str) -> str:
    return content[5:].strip() if content.startswith("CODE:") else ""


def fake_helpers() -> lcb.Helpers:
    return lcb.Helpers(format_prompt=lambda problem: [
        {"role": "user", "content": problem["question_content"]}], extract_code=fake_extract)


class LegTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "out")
        self.data = os.path.join(self.tmp.name, "problems.jsonl")
        with open(self.data, "w") as handle:
            for problem in PROBLEMS:
                handle.write(json.dumps(problem) + "\n")
        self.scorer = os.path.join(self.tmp.name, "fake_scorer.py")
        with open(self.scorer, "w") as handle:
            handle.write(FAKE_SCORER)
        os.chmod(self.scorer, 0o755)
        self.stub = JsonStub(lambda body: (200, completion("CODE: PASS_ME")))
        self.stub._thread.start()
        self.addCleanup(self.stub.close)
        real = lcb.load_helpers
        lcb.load_helpers = lambda src: fake_helpers()
        self.addCleanup(setattr, lcb, "load_helpers", real)

    def run_leg(self, *extra):
        argv = ["--model", "m", "--endpoint", self.stub.endpoint, "--data", self.data,
                "--output-dir", self.out, "--src", self.tmp.name,
                "--scorer-python", self.scorer, "--slots", "4", *extra]
        return lcb.run(lcb.parse_args(argv))

    def result(self):
        with open(os.path.join(self.out, "lcb.result.json")) as handle:
            return json.load(handle)


class PhasesTest(LegTest):
    def test_both_phases_score_every_problem(self):
        block = self.run_leg()
        self.assertEqual(block["items"], 2)
        self.assertEqual(block["scored"], 2)
        self.assertEqual(block["correct"], 2)
        self.assertEqual(block["status"], "pass")
        self.assertEqual(block["no_code"], 0)
        self.assertEqual(block["ungenerated"], 0)
        self.assertEqual(block["slots"], 4)
        self.assertEqual(block["cap"], lcb.LCB_CAP)
        self.assertNotIn("aborted", block)

    def test_generation_lands_in_the_partial_jsonl(self):
        self.run_leg()
        with open(os.path.join(self.out, "m-lcb.partial.jsonl")) as handle:
            records = [json.loads(line) for line in handle]
        self.assertEqual([record["question_id"] for record in records], ["q1", "q2"])
        self.assertTrue(all(record["code"] for record in records))

    def test_the_items_sha_covers_the_run_order(self):
        self.assertEqual(self.run_leg()["items_sha"], lcb.items_sha(PROBLEMS))

    def test_a_transport_failure_fails_the_leg(self):
        self.stub.routes = lambda body: (500, {"error": "boom"})
        block = self.run_leg()
        self.assertEqual(block["failed"], 2)
        self.assertEqual(block["scored"], 0)
        self.assertEqual(block["status"], "fail")

    def test_main_is_the_cli_entry(self):
        argv = ["lcb.py", "--model", "m", "--endpoint", self.stub.endpoint,
                "--data", self.data, "--output-dir", self.out, "--src", self.tmp.name,
                "--scorer-python", self.scorer]
        with mock.patch.object(sys, "argv", argv):
            lcb.main()
        self.assertTrue(os.path.exists(os.path.join(self.out, "lcb.result.json")))

    def test_an_empty_dataset_is_not_run(self):
        empty = os.path.join(self.tmp.name, "empty.jsonl")
        with open(empty, "w") as handle:
            handle.write("\n")
        block = self.run_leg("--data", empty)
        self.assertEqual(block["status"], "not run")
        self.assertEqual(block["notes"], [f"no problems in {empty}"])


class ResumeTest(LegTest):
    def test_finished_problems_are_not_asked_again(self):
        os.makedirs(self.out)
        partial = os.path.join(self.out, "m-lcb.partial.jsonl")
        with open(partial, "w") as handle:
            handle.write("{not json\n")
            handle.write(json.dumps({"question_id": "q2", "code": "PASS_ME"}) + "\n")
        self.run_leg()
        self.assertEqual(len(self.stub.seen), 1)
        block = self.result()
        self.assertEqual(block["generated"], 2)
        self.assertEqual(block["scored"], 2)

    def test_generations_from_a_wider_run_are_not_this_runs(self):
        os.makedirs(self.out)
        partial = os.path.join(self.out, "m-lcb.partial.jsonl")
        with open(partial, "w") as handle:
            handle.write(json.dumps({"question_id": "q2", "code": "PASS_ME"}) + "\n")
            handle.write(json.dumps({"question_id": "stranger", "code": "PASS_ME"}) + "\n")
        block = self.run_leg()
        self.assertEqual(block["generated"], 2)
        self.assertEqual(block["ungenerated"], 0)
        self.assertEqual(block["scored"], 2)

    def test_a_rescore_of_banked_generations_is_not_reported_as_not_run(self):
        os.makedirs(self.out)
        partial = os.path.join(self.out, "m-lcb.partial.jsonl")
        with open(partial, "w") as handle:
            handle.write(json.dumps({"question_id": "q1", "code": "PASS_ME"}) + "\n")
            handle.write(json.dumps({"question_id": "q2", "code": "PASS_ME"}) + "\n")
        block = self.run_leg()
        self.assertEqual(block["items"], 2)
        self.assertEqual(block["scored"], 2)
        self.assertEqual(block["status"], "pass")
        self.assertEqual(block["tokens"], 0)

    def test_the_limit_flag_bounds_generation(self):
        block = self.run_leg("--limit", "1")
        self.assertEqual(len(self.stub.seen), 1)
        self.assertEqual(block["generated"], 1)
        self.assertEqual(block["ungenerated"], 0)

    def test_no_guard_runs_every_problem(self):
        block = self.run_leg("--no-guard", "--max-hours", "0")
        self.assertEqual(len(self.stub.seen), 2)
        self.assertNotIn("aborted", block)


class GuardTest(LegTest):
    def test_an_exhausted_budget_stops_and_records_the_abort(self):
        block = self.run_leg("--max-hours", "0")
        self.assertEqual(len(self.stub.seen), 1)
        self.assertTrue(block["aborted"])
        self.assertIn("budget", block["abort_reason"])
        self.assertEqual(block["generated"], 1)
        self.assertEqual(block["ungenerated"], 1)
        with open(os.path.join(self.out, "m-lcb.aborted.json")) as handle:
            aborted = json.load(handle)
        self.assertEqual(aborted["generated"], 1)
        self.assertEqual(aborted["with_code"], 1)

    def test_problems_that_never_emit_code_fail_the_leg(self):
        self.stub.routes = lambda body: (200, completion("plain prose, no code fence"))
        block = self.run_leg()
        self.assertEqual(block["no_code"], 2)
        self.assertEqual(block["scored"], 0)
        self.assertEqual(block["status"], "fail")

    def test_a_failing_scorer_fails_the_leg(self):
        broken = os.path.join(self.tmp.name, "broken_scorer.py")
        with open(broken, "w") as handle:
            handle.write("#!/bin/sh\nexit 3\n")
        os.chmod(broken, 0o755)
        block = self.run_leg("--scorer-python", broken)
        self.assertEqual(block["scored"], 0)
        self.assertEqual(block["status"], "fail")
        self.assertIn("scorer exited 3", block["errors"])

    def test_a_problem_missing_from_the_detail_scores_as_failed(self):
        sparse = os.path.join(self.tmp.name, "sparse_scorer.py")
        with open(sparse, "w") as handle:
            handle.write("#!/usr/bin/env python3\n"
                         "import json, sys\n"
                         "json.dump({'pass@1': 0.0, 'detail': {}}, open(sys.argv[3], 'w'))\n")
        os.chmod(sparse, 0o755)
        block = self.run_leg("--scorer-python", sparse)
        self.assertEqual(block["scored"], 2)
        self.assertEqual(block["correct"], 0)

    def test_the_stall_guard_fires_when_the_engine_stops_answering(self):
        guard = Guard(max_hours=8.0, stall_min=10, max_failures=5, started_at=0.0)
        self.assertFalse(guard.record(FailureKind.ENGINE, 60.0).stop)
        decision = guard.record(FailureKind.ENGINE, 11 * 60.0)
        self.assertTrue(decision.stop)
        self.assertIn("minutes", decision.reason)

    def test_a_slow_answer_with_no_code_is_not_a_stall(self):
        """One problem at the 114,688-token cap runs longer than the stall window."""
        guard = Guard(max_hours=8.0, stall_min=10, max_failures=5, started_at=0.0)
        self.assertFalse(guard.record(FailureKind.NONE, 60.0).stop)
        self.assertFalse(guard.record(FailureKind.NO_CODE, 60.0 + 11 * 60.0).stop)
        self.assertFalse(guard.record(FailureKind.NONE, 60.0 + 23 * 60.0).stop)

    def test_a_no_code_streak_stops_the_leg(self):
        guard = Guard(max_hours=8.0, stall_min=10, max_failures=5, started_at=0.0)
        for _ in range(4):
            self.assertFalse(guard.record(FailureKind.NO_CODE, 60.0).stop)
        decision = guard.record(FailureKind.NO_CODE, 61.0)
        self.assertTrue(decision.stop)
        self.assertIn("no code", decision.reason)

    def test_a_failure_streak_stops_the_leg(self):
        guard = Guard(max_hours=8.0, stall_min=10, max_failures=5, started_at=0.0)
        for _ in range(4):
            self.assertFalse(guard.record(FailureKind.ENGINE, 60.0).stop)
        decision = guard.record(FailureKind.ENGINE, 61.0)
        self.assertTrue(decision.stop)
        self.assertIn("engine", decision.reason)

    def test_remaining_seconds_floors_at_zero(self):
        guard = Guard(max_hours=1.0, stall_min=10, max_failures=5, started_at=0.0)
        self.assertEqual(guard.remaining_seconds(600.0), 3000.0)
        self.assertEqual(guard.remaining_seconds(7200.0), 0.0)


class WorkerTest(unittest.TestCase):
    def test_run_metrics_scores_an_aligned_batch(self):
        payload = {"problems": [{"question_id": "q1"}, {"question_id": "q2"}],
                   "generations": [["PASS_ME"], ["nope"]],
                   "workers": 1, "exec_timeout": 6}

        def metrics(samples, generations, num_process_evaluate, timeout, debug):
            self.assertEqual(generations, [["PASS_ME"], ["nope"]])
            self.assertEqual(num_process_evaluate, 1)
            self.assertEqual(timeout, 6)
            return {"pass@1": 0.5, "detail": {"pass@1": {"0": 1.0, "1": 0.0}}}, None, None

        class FakeProblem:
            def __init__(self, raw):
                self.raw = raw

            def get_evaluation_sample(self):
                return self.raw

        result = lcb_worker.run_metrics(payload, metrics, FakeProblem)
        self.assertEqual(result["pass@1"], 0.5)
        self.assertEqual(result["detail"], {"0": 1.0, "1": 0.0})


class WorkerEntryTest(unittest.TestCase):
    """The worker runs as `python lcb_worker.py <input> <output>`; the scorer builds that."""

    def test_the_two_scorer_arguments_are_the_input_and_output_paths(self):
        self.assertEqual(lcb_worker.paths_from(["in.json", "out.json"]),
                         ("in.json", "out.json"))

    def test_the_real_worker_scores_through_a_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = fake_checkout(os.path.join(tmp, "checkout"))
            write_module(os.path.join(checkout, "lcb_runner", "benchmarks",
                                      "code_generation.py"),
                         "class CodeGenerationProblem:\n"
                         "    def __init__(self, **fields):\n"
                         "        self.fields = fields\n"
                         "    def get_evaluation_sample(self):\n"
                         "        return self.fields\n")
            write_module(os.path.join(checkout, "lcb_runner", "evaluation", "__init__.py"), "")
            write_module(os.path.join(checkout, "lcb_runner", "evaluation",
                                      "compute_code_generation_metrics.py"),
                         "def codegen_metrics(samples, generations, num_process_evaluate,\n"
                         "                    timeout, debug):\n"
                         "    detail = {str(i): 1.0 if 'PASS_ME' in g[0] else 0.0\n"
                         "              for i, g in enumerate(generations)}\n"
                         "    return {'pass@1': 0.5, 'detail': {'pass@1': detail}}, None, None\n")
            payload = {"problems": [{"question_id": "q1"}, {"question_id": "q2"}],
                       "generations": [["PASS_ME"], ["nope"]], "workers": 1, "exec_timeout": 6}
            input_path = os.path.join(tmp, "in.json")
            output_path = os.path.join(tmp, "out.json")
            with open(input_path, "w") as handle:
                json.dump(payload, handle)
            result = lcb_score.subprocess.run(
                [sys.executable, lcb_score.WORKER_SCRIPT, input_path, output_path],
                cwd=checkout, env={**os.environ, "PYTHONPATH": checkout},
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(output_path) as handle:
                self.assertEqual(json.load(handle)["detail"], {"0": 1.0, "1": 0.0})


def write_module(path: str, body: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(body)


def fake_checkout(root: str) -> str:
    """A stand-in for the LiveCodeBench checkout: the four symbols load_helpers imports."""
    write_module(os.path.join(root, "lcb_runner", "__init__.py"), "")
    write_module(os.path.join(root, "lcb_runner", "lm_styles.py"),
                 "class LMStyle:\n    OpenAIChat = 'chat'\n")
    write_module(os.path.join(root, "lcb_runner", "benchmarks", "__init__.py"), "")
    write_module(os.path.join(root, "lcb_runner", "benchmarks", "code_generation.py"),
                 "class CodeGenerationProblem:\n"
                 "    def __init__(self, **fields):\n"
                 "        self.fields = fields\n")
    write_module(os.path.join(root, "lcb_runner", "prompts", "__init__.py"), "")
    write_module(os.path.join(root, "lcb_runner", "prompts", "code_generation.py"),
                 "def format_prompt_generation(problem, style):\n"
                 "    return [{'role': 'user', 'content': problem.fields['question_content']}]\n")
    write_module(os.path.join(root, "lcb_runner", "utils", "__init__.py"), "")
    write_module(os.path.join(root, "lcb_runner", "utils", "extraction_utils.py"),
                 "def extract_code(content, style):\n"
                 "    return 'CODE' if '```' in content else None\n")
    return root


class CheckoutHelpersTest(unittest.TestCase):
    """load_helpers is the seam between this leg and the interpreter that owns the checkout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = fake_checkout(os.path.join(self.tmp.name, "checkout"))

    def test_the_prompt_comes_from_the_checkout_helper(self):
        helpers = lcb.load_helpers(self.src)
        prompt = helpers.format_prompt({"question_id": "q1", "question_content": "sum two"})
        self.assertEqual(prompt, [{"role": "user", "content": "sum two"}])

    def test_a_fenced_answer_is_extracted_and_prose_comes_back_empty(self):
        helpers = lcb.load_helpers(self.src)
        self.assertEqual(helpers.extract_code("```python\npass\n```"), "CODE")
        self.assertEqual(helpers.extract_code("no code at all"), "")

    def test_the_import_leaves_the_working_directory_where_it_found_it(self):
        before = os.getcwd()
        lcb.load_helpers(self.src)
        self.assertEqual(os.getcwd(), before)

    def test_an_interpreter_without_the_dependencies_names_itself(self):
        empty = os.path.join(self.tmp.name, "empty_checkout")
        os.makedirs(empty)
        for cached in [name for name in sys.modules if name.startswith("lcb_runner")]:
            del sys.modules[cached]
        with self.assertRaises(lcb.CheckoutImportError) as caught:
            lcb.load_helpers(empty)
        self.assertIn(sys.executable, str(caught.exception))
        self.assertIn("interpreter field", str(caught.exception))

    def tearDown(self):
        for cached in [name for name in sys.modules if name.startswith("lcb_runner")]:
            del sys.modules[cached]
        if self.src in sys.path:
            sys.path.remove(self.src)


class WrongInterpreterTest(LegTest):
    def test_a_checkout_that_cannot_import_fails_the_leg_and_names_the_interpreter(self):
        reason = (f"{sys.executable} cannot import the checkout's helpers "
                  f"(No module named 'datasets')")
        lcb.load_helpers = mock.Mock(side_effect=lcb.CheckoutImportError(reason))
        block = self.run_leg()
        self.assertEqual(block["status"], "not run")
        self.assertEqual(block["wrong_interpreter"], sys.executable)
        self.assertIn("datasets", block["reason"])


class ScorerInterpreterTest(unittest.TestCase):
    """Scoring must never spawn an interpreter that is not on this machine.

    The leg shipped with one machine's absolute path as the scorer default, so on any
    other box generation finished and the last step died with FileNotFoundError.
    """

    def test_a_present_interpreter_is_used(self):
        self.assertEqual(lcb_score.interpreter(sys.executable), sys.executable)

    def test_a_vanished_interpreter_degrades_to_this_one(self):
        gone = "/nope/benchmark-venv/bin/python3"
        self.assertFalse(os.path.exists(gone))
        self.assertEqual(lcb_score.interpreter(gone), sys.executable)

    def test_the_env_var_can_point_at_the_scorer(self):
        with mock.patch.object(lcb_score.os.path, "exists", return_value=True):
            with mock.patch.dict(os.environ, {"LCB_SCORER_PYTHON": "/env/py"}):
                self.assertEqual(lcb_score.interpreter(""), "/env/py")

    def test_the_score_step_never_spawns_a_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = mock.Mock(output_dir=tmp, src=tmp, workers=1, exec_timeout=1,
                             scorer_python="/nope/benchmark-venv/bin/python3")
            problems = [{"question_id": "q1"}]
            done = {"q1": {"code": "print(1)"}}
            seen = {}

            class Completed:
                returncode = 1

            def fake_run(argv, **kwargs):
                seen["argv"] = argv
                return Completed()

            with mock.patch.object(lcb_score.subprocess, "run", side_effect=fake_run):
                lcb_score.score(problems, done, args)
            self.assertTrue(os.path.exists(seen["argv"][0]))

    def test_a_relative_output_dir_reaches_the_scorer_as_absolute_paths(self):
        """The scorer runs inside the checkout, where a relative path points at nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "runs", "model", "legs")
            os.makedirs(out)
            checkout = os.path.join(tmp, "checkout")
            os.makedirs(checkout)
            args = mock.Mock(output_dir=os.path.join("runs", "model", "legs"), src=checkout,
                             workers=1, exec_timeout=1, scorer_python=sys.executable)
            seen = {}

            class Completed:
                returncode = 1

            def fake_run(argv, **kwargs):
                seen["argv"], seen["cwd"] = argv, kwargs["cwd"]
                return Completed()

            previous = os.getcwd()
            os.chdir(tmp)
            try:
                with mock.patch.object(lcb_score.subprocess, "run", side_effect=fake_run):
                    lcb_score.score([{"question_id": "q1"}], {"q1": {"code": "print(1)"}}, args)
            finally:
                os.chdir(previous)
            input_path, output_path = seen["argv"][-2:]
            self.assertEqual(seen["cwd"], checkout)
            self.assertTrue(os.path.isabs(input_path) and os.path.isabs(output_path))
            self.assertTrue(os.path.exists(os.path.realpath(input_path)))
            self.assertEqual(os.path.realpath(os.path.dirname(input_path)), os.path.realpath(out))


if __name__ == "__main__":
    unittest.main()
