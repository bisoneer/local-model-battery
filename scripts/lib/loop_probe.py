"""Does the model stop on its own at the battery's sampling? Ask before any leg spends hours finding out.

A hybrid-reasoning model can fall into a repetition loop inside its thinking under greedy
decoding: the cap is the only thing that ends the reply, and the content comes back empty.
The legs then score a floor, not the model. The probe sends a few varied prompts through the
same call the legs use (harness.ask), at the legs' own temperature, cap and thinking switch.
Vendor sampling is only a cross-check run after a failure, to say whose fault the loop is.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from scripts.lib import harness
from scripts.lib.behavior import Outcome
from scripts.lib.harness import LegArgs
from scripts.lib.model import post_chat

# More than this share of failed prompts blocks the run. One in fourteen is tolerated.
TOLERANCE = 0.10
# The most prompts re-asked at vendor sampling: enough to see whether the loop clears.
CROSS_CHECK_PROMPTS = 4
PROBE_TIMEOUT_S = 600
SHOWN_FAILURES = 2
PROBLEMS = ("looped", "capped", "empty", "request failed")

# Interleaved by kind so an early stop has already seen more than one kind of prompt.
PROMPTS: tuple[tuple[str, str], ...] = (
    ("constraint", "Write a short note to a neighbor about a lost cat. Your entire reply must "
                   "be in lowercase letters, with no capital letters at all, and it must not "
                   "contain a single comma."),
    ("math", "A train leaves at 9:15 and travels 156 km at a steady 48 km/h. When does it "
             "arrive? Give the time and show the working briefly."),
    ("code", "Write a Python function that returns the second largest distinct value in a "
             "list of integers, or None if there is none."),
    ("chat", "In two sentences, explain why the sky is blue."),
    ("constraint", "Write exactly 3 paragraphs about the benefits of walking to work. "
                   "Separate paragraphs with the markdown divider ***. Do not use any commas."),
    ("math", "How many positive integers below 200 are divisible by 3 or 5 but not both?"),
    ("code", "Write a Python function that checks whether a string of brackets ()[]{} is "
             "balanced."),
    ("chat", "Give me three ideas for a quiet weekend at home."),
    ("constraint", "Describe a thunderstorm in at least 80 words. Write the whole answer in "
                   "lowercase, and end it with the exact phrase: is there anything else i "
                   "can help with?"),
    ("math", "If f(x) = 3x^2 - 12x + 7, find the minimum value of f and the x where it occurs."),
    ("code", "Write a SQL query that returns the three customers with the highest total order "
             "value from tables customers(id, name) and orders(id, customer_id, amount)."),
    ("chat", "What is the difference between a virus and a bacterium?"),
    ("constraint", "Write a two-paragraph product description for a steel water bottle. Use "
                   "no commas and wrap the whole reply in double quotation marks."),
    ("math", "Solve for x: 2^(x+1) + 2^x = 96."),
)


@dataclass(frozen=True)
class Sampling:
    """A vendor's recommended decoding settings, used only to cross-check a failed probe."""

    temperature: float
    top_p: float | None = None
    top_k: int | None = None

    def describe(self) -> str:
        parts = [f"temperature {self.temperature}"]
        if self.top_p is not None:
            parts.append(f"top_p {self.top_p}")
        if self.top_k is not None:
            parts.append(f"top_k {self.top_k}")
        return ", ".join(parts)


@dataclass(frozen=True)
class Verdict:
    """What one probe prompt did."""

    kind: str
    problem: str  # "", "looped", "empty", or "request failed"
    tokens: int = 0
    note: str = ""


def load_vendor_sampling(profile_path: str) -> Sampling | None:
    """The profile's [vendor_sampling] table, or None when it has none."""
    if not profile_path:
        return None
    try:
        table = tomllib.loads(Path(profile_path).read_text()).get("vendor_sampling")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(table, dict) or "temperature" not in table:
        return None
    return Sampling(temperature=float(table["temperature"]),
                    top_p=None if table.get("top_p") is None else float(table["top_p"]),
                    top_k=None if table.get("top_k") is None else int(table["top_k"]))


def sampling_matches_standard(standard: dict) -> Outcome:
    """The standard pins the sampling; the legs must actually send it."""
    pinned = standard.get("sampling", {}) if isinstance(standard, dict) else {}
    wrong = []
    for key, applied in (("temperature", harness.DEFAULT_TEMPERATURE),
                         ("seed", harness.DEFAULT_SEED)):
        if key in pinned and pinned[key] != applied:
            wrong.append(f"standard pins {key} {pinned[key]}, the legs send {applied}")
    if wrong:
        return Outcome(False, "; ".join(wrong) + ": a pinned setting the legs ignore")
    return Outcome(True, f"the legs send the pinned sampling "
                         f"(temperature {harness.DEFAULT_TEMPERATURE}, seed {harness.DEFAULT_SEED})")


def _ask(kind: str, prompt: str, args: LegArgs, sampling: Sampling | None):
    """One reply: the leg's own call, or the same call at the vendor's sampling."""
    cfg = harness.leg_config(args)
    messages = [{"role": "user", "content": prompt}]
    if sampling is None:
        return harness.ask(cfg, messages, args)
    body = dict(harness.thinking_body(args.thinking) or {})
    if sampling.top_p is not None:
        body["top_p"] = sampling.top_p
    if sampling.top_k is not None:
        body["top_k"] = sampling.top_k
    return post_chat(cfg, messages, max_tokens=args.cap, temperature=sampling.temperature,
                     extra_body=body or None)


def _classify(kind: str, response) -> Verdict:
    """What a reply that arrived says about the model: stopped, looped, capped or empty."""
    tokens = response.completion_tokens
    chars = len(response.content)
    if response.finish_reason == "length" and not response.content:
        return Verdict(kind, "looped", tokens,
                       f"finish=length at {tokens} tokens, 0 content chars")
    if harness.is_runaway(response):
        return Verdict(kind, "looped", tokens, f"the same text repeating over {tokens} tokens")
    if response.finish_reason == "length":
        return Verdict(kind, "capped", tokens,
                       f"cut off at the cap after {tokens} tokens ({chars} content chars)")
    if not response.content:
        return Verdict(kind, "empty", tokens, f"empty content after {tokens} tokens")
    return Verdict(kind, "", tokens)


def _verdict(kind: str, prompt: str, args: LegArgs, sampling: Sampling | None) -> Verdict:
    """Judge one prompt. A failed request is asked once more: a flake is not the model."""
    response = _ask(kind, prompt, args, sampling)
    if not response.ok:
        response = _ask(kind, prompt, args, sampling)
    if not response.ok:
        return Verdict(kind, "request failed", note=str(response.error or response.status))
    return _classify(kind, response)


def _run(prompts: tuple[tuple[str, str], ...], args: LegArgs,
         sampling: Sampling | None, stop_at: float) -> tuple[list[Verdict], list[tuple[str, str]]]:
    """Ask in order; stop once the failures already exceed what the tolerance allows."""
    verdicts, failed = [], []
    for kind, prompt in prompts:
        verdict = _verdict(kind, prompt, args, sampling)
        verdicts.append(verdict)
        if verdict.problem:
            failed.append((kind, prompt))
            if len(failed) > stop_at:
                break
    return verdicts, failed


def _tally(verdicts: list[Verdict]) -> str:
    counts = {problem: sum(1 for v in verdicts if v.problem == problem)
              for problem in PROBLEMS}
    return ", ".join(f"{count} {problem}" for problem, count in counts.items() if count)


def _cross_check(failed: list[tuple[str, str]], args: LegArgs, vendor: Sampling) -> str:
    """Re-ask the failed prompts at the vendor's sampling and say what that shows.

    Four prompts cannot carry a tolerance, so the attribution needs them all to clear (a
    greedy-decoding failure) or none to clear (the serve). Anything between is reported
    as a count and left to the operator.
    """
    subset = tuple(failed[:CROSS_CHECK_PROMPTS])
    _verdicts, again = _run(subset, args, vendor, stop_at=len(subset))
    cleared = len(subset) - len(again)
    named = f"{cleared} of {len(subset)} cleared at vendor sampling ({vendor.describe()})"
    if cleared == len(subset):
        return (f" All {len(subset)} re-asked prompts finished cleanly at vendor sampling "
                f"({vendor.describe()}): this is a greedy-decoding failure. Decide before the "
                f"run: keep the standard sampling for comparability and queue a labeled "
                f"vendor-sampling rerun, then start with --skip-loop-probe.")
    if cleared == 0:
        return (f" None of the {len(subset)} re-asked prompts finish at vendor sampling "
                f"({vendor.describe()}) either. Look at the serving setup (template, kv "
                f"type, context), not the sampling.")
    return f" Mixed: {named}. Inspect the failures before deciding what to change."


def _advice(verdicts: list[Verdict], failed: list[tuple[str, str]], args: LegArgs,
            vendor: Sampling | None) -> str:
    kinds = {v.problem for v in verdicts if v.problem}
    if kinds == {"request failed"}:
        return (" The endpoint failed, not the model: check that it is up and re-run the "
                "probe. Do not skip it.")
    advice = ""
    if kinds & {"looped"}:
        advice += (" A looped reply never stops by itself, so every leg would score a floor, "
                   "not the model.")
    if kinds & {"capped"}:
        advice += " A reply cut off at the cap is scored as a failure on every leg."
    if vendor is None:
        return advice + " The profile has no [vendor_sampling] table, so no cross-check ran."
    return advice + _cross_check(failed, args, vendor)


def loop_probe(args: LegArgs, vendor: Sampling | None = None) -> Outcome:
    """Pass when at most TOLERANCE of the probe prompts loop, come back empty or fail."""
    total = len(PROMPTS)
    verdicts, failed = _run(PROMPTS, args, None, stop_at=TOLERANCE * total)
    setting = f"temperature {args.temperature}, cap {args.cap}, thinking {args.thinking}"
    if len(failed) / total <= TOLERANCE:
        mean = sum(v.tokens for v in verdicts) / max(1, len(verdicts))
        stopped = len(verdicts) - len(failed)
        tolerated = "".join(f", {len(failed)} tolerated ({v.problem})"
                            for v in verdicts if v.problem)
        return Outcome(True, f"{stopped} of {len(verdicts)} prompts stopped on their own at "
                             f"{setting} (mean {mean:.0f} tokens{tolerated})")
    shown = [f"{v.kind}: {v.note}" for v in verdicts if v.problem][:SHOWN_FAILURES]
    detail = (f"{len(failed)} of {len(verdicts)} probe prompts failed at battery sampling "
              f"({setting}): {_tally(verdicts)}. e.g. {'; '.join(shown)}.")
    return Outcome(False, detail + _advice(verdicts, failed, args, vendor))
