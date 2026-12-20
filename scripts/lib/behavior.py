"""Behavior checks: ask the endpoint for things only a correct serving layer can do.

The wiring checks in preflight (reachable, right context, thinking switch) cannot see a
serving layer that quietly drops the `tools` field, or mis-tokenizes its prompts. A run on
such a layer finishes, writes numbers and is invalid, and the only symptom is a score far
below its peers. These checks send the request that would expose it, before the run starts.

Three kinds live here, none of them tied to the orchestrator, so they test against a stub:

    tool_round_trip   one request with a tool, one follow-up carrying the tool result
    canary_verdict    whether a leg run on a handful of items really produced a score
    profile_checks    commands a model profile declares for its own serving stack
"""
from __future__ import annotations

import json
import shlex
import subprocess
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Legs that send `tools` to the endpoint. The round trip runs when any of them is planned.
TOOL_LEGS = frozenset({"toolbench", "hermesagent20"})

# Legs the canary leaves alone: the gate leg is itself a smoke test, and ctxspeed is a
# long-context sweep with no item list to cut down.
CANARY_SKIP = frozenset({"selftest", "ctxspeed"})

# Legs that report counts, not a score: refusal writes items and no scored/correct figure.
COUNT_ONLY_LEGS = frozenset({"refusal"})

CANARY_ITEMS = 3
CANARY_BUDGET_S = 1800
PROFILE_CMD_TIMEOUT_S = 900

ROUND_TRIP_CAP = 4096
ROUND_TRIP_TIMEOUT_S = 600.0
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}
QUESTION = "What's the weather in Paris right now? Use the tool."
TOOL_RESULT = {"city": "Paris", "temp_c": 17, "sky": "overcast"}
# A reply built from the tool result has to say the temperature the tool reported.
EXPECTED_IN_ANSWER = "17"


@dataclass(frozen=True)
class Outcome:
    """What a behavior check found: pass or fail, and one line saying why."""

    ok: bool
    detail: str


def _post(endpoint: str, api_key: str, body: dict, timeout_s: float) -> tuple[dict | None, str]:
    """POST one chat completion; the parsed reply, or the reason there is none."""
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            return json.loads(reply.read()), ""
    except urllib.error.HTTPError as exc:
        with exc:
            return None, f"HTTP {exc.code}: {exc.read()[:200].decode('utf-8', 'replace')}"
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _message(payload: dict | None) -> dict | None:
    """The assistant message out of a completion, or None when the shape is wrong."""
    try:
        return payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None


def _first_turn(message: dict) -> tuple[list, str]:
    """The tool calls the model made, or the reason it made none a harness could use."""
    calls = message.get("tool_calls") or []
    if not calls:
        said = (message.get("content") or "").strip().replace("\n", " ")[:80]
        return [], (f"a tool was offered and the reply had no tool_calls (it said: {said!r}): "
                    f"the serving layer drops tools or fails to parse the call")
    function = calls[0].get("function") or {}
    if function.get("name") != "get_weather":
        return [], f"the call named {function.get('name')!r}, not 'get_weather'"
    try:
        arguments = json.loads(function.get("arguments") or "")
    except ValueError:
        return [], f"the call arguments are not JSON: {function.get('arguments')!r:.80}"
    if "paris" not in str(arguments.get("city", "")).lower():
        return [], f"the call arguments do not name Paris: {arguments}"
    return calls, ""


def tool_round_trip(endpoint: str, model: str, api_key: str,
                    timeout_s: float = ROUND_TRIP_TIMEOUT_S, cap: int = ROUND_TRIP_CAP) -> Outcome:
    """A tool is offered, the model must call it, and must use the result it is handed back.

    Both halves matter: a layer can emit the call and still garble the tool-role message on
    the way back in, which breaks every multi-turn tool scenario.
    """
    messages = [{"role": "user", "content": QUESTION}]
    body = {"model": model, "messages": messages, "tools": [WEATHER_TOOL],
            "tool_choice": "auto", "temperature": 0.0, "max_tokens": cap}
    payload, error = _post(endpoint, api_key, body, timeout_s)
    message = _message(payload)
    if message is None:
        return Outcome(False, f"turn 1 got no completion ({error or 'unexpected reply shape'})")
    calls, why = _first_turn(message)
    if why:
        return Outcome(False, f"turn 1: {why}")
    follow_up = [*messages,
                 {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0].get("id", ""),
                  "content": json.dumps(TOOL_RESULT)}]
    payload, error = _post(endpoint, api_key, {**body, "messages": follow_up}, timeout_s)
    message = _message(payload)
    if message is None:
        return Outcome(False, f"turn 2 got no completion ({error or 'unexpected reply shape'})")
    answer = (message.get("content") or "").strip()
    if message.get("tool_calls"):
        return Outcome(False, "turn 2: the model called the tool again instead of answering")
    if EXPECTED_IN_ANSWER not in answer:
        return Outcome(False, f"turn 2: the answer ignores the tool result: {answer[:80]!r}")
    return Outcome(True, "called get_weather(Paris), then answered from the tool result")


def _did_not_run(block: dict | None, last_error: str, killed: bool) -> Outcome | None:
    """A canary that never produced a usable block, or died producing it."""
    if killed:
        return Outcome(False, f"did not finish {CANARY_ITEMS} items in {CANARY_BUDGET_S // 60} "
                              f"minutes; the full leg budget cannot be trusted")
    if block is None:
        return Outcome(False, f"wrote no result block{': ' + last_error if last_error else ''}")
    if last_error:
        return Outcome(False, f"died on: {last_error}")
    return None


def _ran_badly(block: dict) -> Outcome | None:
    """A block whose items failed to run, timed out or were cut off before an answer."""
    if block.get("status") in ("timeout", "stalled"):
        return Outcome(False, f"status {block['status']}: {block.get('reason', '')}")
    if block.get("failed") or block.get("errors"):
        first = (block.get("errors") or [""])[0]
        return Outcome(False, f"{block.get('failed', 0)} of {block.get('items', 0)} items failed "
                              f"to run: {first[:160]}")
    if block.get("timeout_hits"):
        return Outcome(False, f"{block['timeout_hits']} items hit the per-item timeout")
    return _cut_off(block)


def _cut_off(block: dict) -> Outcome | None:
    """Replies the cap or a loop ended. None is unmeasured and never judged.

    On a few items any cut-off reply is more than the tolerated share: the full leg would
    read a floor.
    """
    for key, what in (("cap_hits", "cap cut a reply short"), ("runaway", "reply ran away")):
        if block.get(key):
            return Outcome(False, f"{block[key]} of {block.get('items', 0)} items: {what} "
                                  f"({key}); the full leg would score a floor, not the model")
    return None


def canary_verdict(block: dict | None, last_error: str = "", killed: bool = False) -> Outcome:
    """Whether a leg run on a few items produced a real score.

    Accuracy on three items says nothing and is not judged. What is judged is whether the
    leg ran: it finished, scored at least one item, no item died on infrastructure and no
    reply was cut off.
    """
    failed = _did_not_run(block, last_error, killed)
    if failed or block is None:
        return failed or Outcome(False, "wrote no result block")
    failed = _ran_badly(block)
    if failed:
        return failed
    count_only = block.get("leg") in COUNT_ONLY_LEGS
    counted = block.get("items", 0) if count_only else block.get("scored", 0)
    if not counted:
        return Outcome(False, "scored no items")
    return Outcome(True, f"{counted} items {'counted' if count_only else 'scored'}, "
                         f"{block.get('correct', 0)} correct, {block.get('tps', 0)} tok/s")


def profile_checks(profile_path: str) -> list[tuple[str, Outcome]]:
    """Run the commands a profile lists under `preflight_cmds`; each must exit zero.

    The battery cannot know that one model sits behind a custom wrapper, or what would break
    it. The profile can: it names the parity and equivalence scripts that ship with the
    wrapper, and the battery refuses to start when they fail.
    """
    if not profile_path:
        return []
    try:
        profile = tomllib.loads(Path(profile_path).read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return []
    results = []
    for command in profile.get("preflight_cmds", []):
        argv = shlex.split(command)
        name = next((Path(part).name for part in argv if part.endswith(".py")),
                    Path(argv[0]).name if argv else command)
        try:
            done = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=PROFILE_CMD_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            results.append((name, Outcome(False, f"{type(exc).__name__}: {exc}")))
            continue
        lines = (done.stdout + done.stderr).strip().splitlines()
        results.append((name, Outcome(done.returncode == 0,
                                      f"exit {done.returncode}: {lines[-1][:160] if lines else ''}")))
    return results
