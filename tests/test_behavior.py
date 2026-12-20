"""Behavior checks: a serving layer that drops tools must be caught before the run starts."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.lib import behavior  # noqa: E402
from tests.stub_json import JsonStub  # noqa: E402


def tool_call(name: str = "get_weather", arguments: str = '{"city": "Paris"}') -> dict:
    return {"id": "abc123", "type": "function", "function": {"name": name, "arguments": arguments}}


def reply(content: str = "", calls: list | None = None) -> tuple[int, dict]:
    message: dict = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return 200, {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


def honest_server(body: dict) -> tuple[int, dict]:
    """A correct layer: calls the tool when offered one, answers from the result."""
    if any(message["role"] == "tool" for message in body["messages"]):
        return reply("It is 17 C and overcast in Paris.")
    return reply(calls=[tool_call()]) if body.get("tools") else reply("I cannot look that up.")


def round_trip(route) -> behavior.Outcome:
    with JsonStub(route) as stub:
        outcome = behavior.tool_round_trip(stub.endpoint, "m", "k", timeout_s=5, cap=64)
        round_trip.seen = stub.seen
    return outcome


class ToolRoundTrip(unittest.TestCase):
    def test_a_correct_layer_passes_and_is_sent_the_tool_and_the_result(self):
        outcome = round_trip(honest_server)
        self.assertTrue(outcome.ok, outcome.detail)
        first, second = (item["body"] for item in round_trip.seen)
        self.assertEqual(first["tools"][0]["function"]["name"], "get_weather")
        self.assertEqual(second["messages"][-1]["role"], "tool")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "abc123")
        self.assertEqual(second["messages"][-2]["tool_calls"][0]["id"], "abc123")

    def test_a_layer_that_drops_tools_fails_and_says_so(self):
        outcome = round_trip(lambda body: reply("I do not have a weather tool."))
        self.assertFalse(outcome.ok)
        self.assertIn("no tool_calls", outcome.detail)

    def test_a_call_to_the_wrong_tool_fails(self):
        outcome = round_trip(lambda body: reply(calls=[tool_call(name="web_search")]))
        self.assertFalse(outcome.ok)
        self.assertIn("web_search", outcome.detail)

    def test_arguments_that_are_not_json_fail(self):
        outcome = round_trip(lambda body: reply(calls=[tool_call(arguments="{city: Paris")]))
        self.assertFalse(outcome.ok)
        self.assertIn("not JSON", outcome.detail)

    def test_arguments_that_miss_the_city_fail(self):
        outcome = round_trip(lambda body: reply(calls=[tool_call(arguments='{"city": "Rome"}')]))
        self.assertFalse(outcome.ok)
        self.assertIn("Paris", outcome.detail)

    def test_a_layer_that_garbles_the_tool_result_fails(self):
        def route(body: dict) -> tuple[int, dict]:
            if any(message["role"] == "tool" for message in body["messages"]):
                return reply("I could not find any weather data.")
            return reply(calls=[tool_call()])
        outcome = round_trip(route)
        self.assertFalse(outcome.ok)
        self.assertIn("ignores the tool result", outcome.detail)

    def test_calling_the_tool_again_instead_of_answering_fails(self):
        outcome = round_trip(lambda body: reply(calls=[tool_call()]))
        self.assertFalse(outcome.ok)
        self.assertIn("again", outcome.detail)

    def test_an_http_error_fails_with_the_status(self):
        outcome = round_trip(lambda body: (500, {"error": "boom"}))
        self.assertFalse(outcome.ok)
        self.assertIn("HTTP 500", outcome.detail)

    def test_an_unreachable_endpoint_fails(self):
        outcome = behavior.tool_round_trip("http://127.0.0.1:1/v1", "m", "k", timeout_s=2)
        self.assertFalse(outcome.ok)


class CanaryVerdict(unittest.TestCase):
    GOOD = {"leg": "math500", "status": "pass", "items": 3, "scored": 3, "correct": 2,
            "failed": 0, "tps": 101.5}

    def test_a_leg_that_scored_items_passes_whatever_the_accuracy(self):
        self.assertTrue(behavior.canary_verdict({**self.GOOD, "correct": 0}).ok)

    def test_no_block_fails_and_carries_the_error(self):
        outcome = behavior.canary_verdict(None, "ModuleNotFoundError: No module named 'sympy'")
        self.assertFalse(outcome.ok)
        self.assertIn("sympy", outcome.detail)

    def test_a_traceback_in_the_log_fails_even_with_a_block(self):
        self.assertFalse(behavior.canary_verdict(self.GOOD, "KeyError: 'x'").ok)

    def test_items_that_failed_to_run_fail_the_canary(self):
        block = {**self.GOOD, "failed": 2, "scored": 1, "errors": ["HTTP 400: no tools"]}
        outcome = behavior.canary_verdict(block)
        self.assertFalse(outcome.ok)
        self.assertIn("HTTP 400", outcome.detail)

    def test_a_leg_that_scored_nothing_fails(self):
        self.assertFalse(behavior.canary_verdict({**self.GOOD, "scored": 0}).ok)

    def test_a_count_only_leg_passes_with_items_and_no_score(self):
        block = {"leg": "refusal", "status": "pass", "items": 3, "scored": 0, "failed": 0, "tps": 90.0}
        self.assertTrue(behavior.canary_verdict(block).ok)
        self.assertFalse(behavior.canary_verdict({**block, "items": 0}).ok)

    def test_item_timeouts_fail(self):
        self.assertFalse(behavior.canary_verdict({**self.GOOD, "timeout_hits": 1}).ok)

    def test_a_canary_the_cap_cut_short_fails(self):
        outcome = behavior.canary_verdict({**self.GOOD, "cap_hits": 1})
        self.assertFalse(outcome.ok)
        self.assertIn("cap", outcome.detail)

    def test_a_runaway_in_the_canary_fails(self):
        outcome = behavior.canary_verdict({**self.GOOD, "runaway": 1})
        self.assertFalse(outcome.ok)
        self.assertIn("runaway", outcome.detail)

    def test_a_leg_that_does_not_measure_cap_hits_is_not_failed_for_them(self):
        block = {**self.GOOD, "cap_hits": None, "runaway": None}
        self.assertTrue(behavior.canary_verdict(block).ok)

    def test_a_stalled_leg_fails(self):
        block = {"leg": "lcb", "status": "stalled", "reason": "no case in 15 minutes"}
        self.assertFalse(behavior.canary_verdict(block).ok)

    def test_a_killed_canary_fails_before_the_block_is_read(self):
        outcome = behavior.canary_verdict(self.GOOD, killed=True)
        self.assertFalse(outcome.ok)
        self.assertIn("did not finish", outcome.detail)


class ProfileChecks(unittest.TestCase):
    def profile(self, commands: list[str]) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "p.toml"
        path.write_text("id = 'x'\npreflight_cmds = " + json.dumps(commands) + "\n")
        return str(path)

    def test_no_profile_and_no_commands_are_no_checks(self):
        self.assertEqual(behavior.profile_checks(""), [])
        self.assertEqual(behavior.profile_checks(self.profile([])), [])

    def test_a_zero_exit_passes_and_a_nonzero_exit_fails_with_its_last_line(self):
        ok_cmd = f"{sys.executable} -c 'print(1)'"
        bad_cmd = f"{sys.executable} -c 'import sys; print(\"3 of 9 differ\"); sys.exit(2)'"
        results = behavior.profile_checks(self.profile([ok_cmd, bad_cmd]))
        self.assertEqual([outcome.ok for _name, outcome in results], [True, False])
        self.assertIn("3 of 9 differ", results[1][1].detail)

    def test_a_command_that_cannot_start_fails(self):
        (_name, outcome), = behavior.profile_checks(self.profile(["/no/such/script"]))
        self.assertFalse(outcome.ok)


if __name__ == "__main__":
    unittest.main()
