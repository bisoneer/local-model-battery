"""The loop probe: a model that runs away at the battery's own sampling is caught before any leg."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.lib import harness, loop_probe  # noqa: E402
from scripts.lib.behavior import Outcome  # noqa: E402
from scripts.lib.harness import LegArgs  # noqa: E402
from scripts.lib.loop_probe import Sampling  # noqa: E402
from tests.stub_json import JsonStub, completion  # noqa: E402

CAP = 4096
VENDOR = Sampling(temperature=1.0, top_p=0.95, top_k=-1)


def clean_server(body: dict) -> tuple[int, dict]:
    return 200, completion(content="a short, clean answer", reasoning="brief thought", tokens=300)


def looping_server(body: dict) -> tuple[int, dict]:
    """A model that loops under greedy decoding and recovers once it is allowed to sample."""
    if body.get("temperature") == 0.0:
        return 200, completion(content="", reasoning="the good sign. " * 50, tokens=CAP,
                               finish_reason="length")
    return clean_server(body)


def always_looping_server(body: dict) -> tuple[int, dict]:
    return 200, completion(content="", reasoning="the good sign. " * 50, tokens=CAP,
                           finish_reason="length")


def probe(route, sampling: Sampling | None = None,
          thinking: str = "on") -> tuple[Outcome, list[dict]]:
    """The probe's verdict and the request bodies the server received."""
    with JsonStub(route) as stub:
        args = LegArgs(model="m", endpoint=stub.endpoint, cap=CAP, thinking=thinking,
                       timeout_s=10)
        outcome = loop_probe.loop_probe(args, vendor=sampling)
        return outcome, [request["body"] for request in stub.seen]


class PromptSet(unittest.TestCase):
    def test_there_are_enough_varied_prompts_to_make_a_ten_percent_rule_meaningful(self):
        self.assertGreaterEqual(len(loop_probe.PROMPTS), 12)
        kinds = {kind for kind, _prompt in loop_probe.PROMPTS}
        self.assertTrue({"constraint", "math", "code", "chat"} <= kinds)


class CleanModel(unittest.TestCase):
    def test_a_model_that_finishes_every_prompt_passes(self):
        outcome, seen = probe(clean_server)
        self.assertTrue(outcome.ok, outcome.detail)
        self.assertEqual(len(seen), len(loop_probe.PROMPTS))

    def test_the_probe_sends_the_legs_own_sampling_and_cap(self):
        _outcome, seen = probe(clean_server)
        for request in seen:
            self.assertEqual(request["temperature"], harness.DEFAULT_TEMPERATURE)
            self.assertEqual(request["max_tokens"], CAP)
            self.assertNotIn("chat_template_kwargs", request)

    def test_thinking_off_is_sent_when_the_legs_would_send_it(self):
        _outcome, seen = probe(clean_server, thinking="off")
        self.assertTrue(all(r["chat_template_kwargs"] == {"enable_thinking": False}
                            for r in seen))


class LoopingModel(unittest.TestCase):
    def test_a_model_that_loops_at_the_battery_sampling_fails(self):
        outcome, _seen = probe(looping_server)
        self.assertFalse(outcome.ok)
        self.assertIn("looped", outcome.detail)
        self.assertIn("finish=length", outcome.detail)
        self.assertIn("temperature 0.0", outcome.detail)

    def test_the_probe_stops_as_soon_as_the_verdict_is_certain(self):
        _outcome, seen = probe(always_looping_server)
        self.assertLessEqual(len(seen), 3)

    def test_one_loop_in_twelve_is_inside_the_ten_percent_tolerance(self):
        calls = []

        def one_bad(body: dict) -> tuple[int, dict]:
            calls.append(body)
            return always_looping_server(body) if len(calls) == 1 else clean_server(body)

        self.assertTrue(probe(one_bad)[0].ok)

    def test_empty_content_that_stopped_cleanly_still_counts_as_a_failed_answer(self):
        def empty(body: dict) -> tuple[int, dict]:
            return 200, completion(content="", reasoning="thought", tokens=200)

        outcome, _seen = probe(empty)
        self.assertFalse(outcome.ok)
        self.assertIn("empty", outcome.detail)


class VendorCrossCheck(unittest.TestCase):
    def test_loops_that_clear_at_vendor_sampling_are_named_a_greedy_decoding_failure(self):
        outcome, seen = probe(looping_server, sampling=VENDOR)
        self.assertFalse(outcome.ok)
        self.assertIn("vendor sampling", outcome.detail)
        self.assertIn("greedy-decoding", outcome.detail)
        sent = [r for r in seen if r["temperature"] == VENDOR.temperature]
        self.assertTrue(sent)
        self.assertEqual(sent[0]["top_p"], VENDOR.top_p)
        self.assertEqual(sent[0]["top_k"], VENDOR.top_k)

    def test_loops_that_survive_vendor_sampling_point_at_the_serving_setup(self):
        outcome, _seen = probe(always_looping_server, sampling=VENDOR)
        self.assertFalse(outcome.ok)
        self.assertIn("serving setup", outcome.detail)

    def test_a_mostly_cleared_loop_is_not_blamed_on_the_serving_setup(self):
        def one_noisy(body: dict) -> tuple[int, dict]:
            if body.get("temperature") == 0.0:
                return always_looping_server(body)
            if body["messages"][0]["content"] == loop_probe.PROMPTS[0][1]:
                return always_looping_server(body)
            return clean_server(body)

        outcome, _seen = probe(one_noisy, sampling=VENDOR)
        self.assertNotIn("serving setup", outcome.detail)
        self.assertNotIn("greedy-decoding failure", outcome.detail)
        self.assertIn("cleared at vendor sampling", outcome.detail)

    def test_without_vendor_sampling_the_probe_does_not_guess(self):
        detail = probe(looping_server)[0].detail
        self.assertNotIn("cleared", detail)
        self.assertNotIn("greedy-decoding", detail)
        self.assertIn("no cross-check ran", detail)


class InfraFailure(unittest.TestCase):
    def test_a_server_error_is_reported_as_a_failed_request_not_a_loop(self):
        outcome, _seen = probe(lambda body: (500, {"error": "boom"}))
        self.assertFalse(outcome.ok)
        self.assertIn("request failed", outcome.detail)
        self.assertNotIn("looped", outcome.detail)
        self.assertNotIn("floor", outcome.detail)
        self.assertNotIn("--skip-loop-probe", outcome.detail)
        self.assertIn("endpoint", outcome.detail)

    def test_a_flake_that_clears_on_the_retry_does_not_count(self):
        calls = []

        def flaky(body: dict) -> tuple[int, dict]:
            calls.append(body)
            return (500, {"error": "boom"}) if len(calls) in (1, 3) else clean_server(body)

        outcome, _seen = probe(flaky)
        self.assertTrue(outcome.ok, outcome.detail)


class TheOtherWaysToFail(unittest.TestCase):
    def test_a_reply_cut_at_the_cap_with_content_is_a_cap_hit_not_a_loop(self):
        def verbose(body: dict) -> tuple[int, dict]:
            return 200, completion(content="a long and fine answer " * 40, reasoning="",
                                   tokens=CAP, finish_reason="length")

        outcome, _seen = probe(verbose)
        self.assertFalse(outcome.ok)
        self.assertIn("cut off at the cap", outcome.detail)
        self.assertNotIn("empty content, so every leg", outcome.detail)

    def test_a_repetition_loop_that_still_stopped_is_caught(self):
        def stopped_loop(body: dict) -> tuple[int, dict]:
            return 200, completion(content="the good sign. " * 400, reasoning="", tokens=900)

        outcome, _seen = probe(stopped_loop)
        self.assertFalse(outcome.ok)
        self.assertIn("looped", outcome.detail)

    def test_the_pass_message_counts_what_stopped_and_names_a_tolerated_failure(self):
        calls = []

        def one_bad(body: dict) -> tuple[int, dict]:
            calls.append(body)
            return always_looping_server(body) if len(calls) == 1 else clean_server(body)

        detail = probe(one_bad)[0].detail
        self.assertIn("13 of 14", detail)
        self.assertIn("1 tolerated (looped)", detail)


class VendorSamplingFromProfile(unittest.TestCase):
    def read(self, text: str):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.toml"
            path.write_text(text)
            return loop_probe.load_vendor_sampling(str(path))

    def test_the_profile_table_becomes_a_sampling(self):
        found = self.read("[vendor_sampling]\ntemperature = 1.0\ntop_p = 0.95\ntop_k = -1\n")
        self.assertEqual(found, Sampling(temperature=1.0, top_p=0.95, top_k=-1))

    def test_a_profile_without_the_table_has_none(self):
        self.assertIsNone(self.read('id = "x"\n'))

    def test_no_profile_has_none(self):
        self.assertIsNone(loop_probe.load_vendor_sampling(""))


class StandardAgreesWithTheLegs(unittest.TestCase):
    def test_equal_temperatures_pass(self):
        outcome = loop_probe.sampling_matches_standard(
            {"sampling": {"temperature": harness.DEFAULT_TEMPERATURE}})
        self.assertTrue(outcome.ok, outcome.detail)

    def test_a_standard_the_legs_do_not_follow_fails_and_names_both(self):
        outcome = loop_probe.sampling_matches_standard({"sampling": {"temperature": 0.6}})
        self.assertFalse(outcome.ok)
        self.assertIn("0.6", outcome.detail)
        self.assertIn(str(harness.DEFAULT_TEMPERATURE), outcome.detail)


if __name__ == "__main__":
    unittest.main()
