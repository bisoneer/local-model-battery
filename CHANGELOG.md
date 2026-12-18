# Changelog

## Unreleased

### Added
- **`ctxspeed` leg: decode speed against context depth.** `scripts/ctxspeed_bench.py` measures decode
  tokens per second as the prompt grows (512 up to 1048576), on free prose and on a verbatim copy of
  the context.
  - It does not trust the served window. It climbs until a rung is refused, clipped, timed out or
    crashes the server, then bisects to within 4096 tokens.
  - The result's `ceiling` block names the deepest depth that worked and the first that failed, with
    the reason.
  - Before climbing it reads the server's window from `/props` and skips rungs that window can only
    refuse, so no hour goes on a prefill that is certain to fail. The top rung lands at the window's
    usable edge, and the result says when the window, not the hardware, ended the climb.
    `--ignore-window` tries every rung anyway.
  - A streaming client (`scripts/lib/stream.py`) splits time to first token from decode time, so
    prefill no longer hides inside a whole-body timing.
  - Filler comes from the bundled datasets, shuffled by seed. A prompt past one corpus pass (about a
    million characters) takes more passes with the words reshuffled inside each piece. No run of
    words repeats, so a speculative drafter cannot win on repetition.
  - The result block carries `per_depth` (median rate, retention against the shallowest depth,
    prefill rate, copy ratio) and `per_trial`. Drafter on versus off is two runs on two server
    launches, compared by `per_depth`.
  - Comparability keys: `cap`, `ctx`, `thinking`, `seed` and `items_sha` (hash of the filler corpus).
- **LCB runner settings in a profile.** A `[leg.lcb]` table sets the guard (`no_guard`,
  `max_consecutive_failures`, `stall_min`, `max_hours`) and the scorer (`workers`, `exec_timeout`).
  `[leg.lcb.hardware."<text>"]` overrides it on a host whose GPU name contains the text. The
  orchestrator appends the flags to the leg's command and the plan reports them as
  `profile_args:lcb`. The cap and window stay the standard's. `profiles/inkling-2-mini-fitq.toml`
  turns the guard off.
- `scripts/tools/probe_lcb_problem.py` replays one LiveCodeBench problem greedy and at recommended
  sampling, to tell a sampling runaway from a model one.
- `scripts/tools/regrade_math500.py RUN_DIR` regrades a finished run from its saved outputs under the
  current grader and writes a csv and a summary. It reproduces the Maya numbers (214 as written, 267
  strict, 478 current: 267 + 202 last-line + 9 answer-first; 7 cap hits, 9 repetition stops) and
  FITQ's (239, 238, 465).

### Changed
- **`ctxspeed` runs second**, right after the `selftest` gate and before `math500`. The catalog order
  in `legs.toml` is the run order. Pass `--legs` to leave it out.
- **MATH-500 grader reads any final answer by value, not by format.** The prompt never asks for
  `\boxed{}`, so a model that answered in prose or inline math scored near zero for format, not for
  the math. The prompt is unchanged.
  - `_grade_answer` is two readers. The strict one (boxed or inline-math answer, sympy compare) runs
    first, and a strict pass is never taken back. The tolerant reader in `scripts/lib/math_answer.py`
    runs second. It reads the end of the reply (bold, `answer is`, display block, last line), then
    the first line for a model that leads with the answer. It compares by value: units, `x =`,
    percent, decimal against fraction, ordered pairs, `\pm`, matrices.
  - A final answer wrapped in `\(...\)` is accepted as well as `\boxed{}`. Common LaTeX (`\dfrac`,
    `\cdot`, `\pi`, spacing) is rewritten on both gold and prediction before the compare.
  - A lone `$` is not trusted to open a math span (it collides with currency).
  - Cap hits (empty reply, `finish_reason` length) are reported apart from wrong answers.
- Docs: `skill/SKILL.md` pitfalls now cover three things the Inkling 2 Mini FITQ run hit:
  HermesAgent-20's 403 from a Host-checking engine (`--allowed-host 172.17.0.1`), a guard-aborted
  LiveCodeBench run being invalid (rerun with `--no-guard`, report the no-code count), and regrading
  a prose-answering model's MATH-500 before comparing it.

### Fixed
- **IFBench `nltk_data` check asked the wrong interpreter.** It probed the planner's own
  interpreter, so a host whose benchmark venv carried `nltk` still read "the nltk module is not
  installed". The check now runs under `IFBENCH_PYTHON` when set, and `--ifbench-python` defaults to
  the same variable, so the plan and the run agree on which interpreter verifies.
- An answer sympy cannot read is wrong, not fatal. `PARSE_ERRORS` names every sympy error family
  seen on real saved answers (`SympifyError`, `TokenError`, `BasePolynomialError`, ...), and each hit
  is logged. One unreadable answer once ended a leg after 102 of 500 cases.
- **LCB ran the wrong size and the wrong clock.** `leg_command` never passed the plan's item count
  or wall clock, so a leg planned for 100 problems generated all 175 and stopped at the adapter's
  8 h default before scoring. `BOUNDED_LEGS` now puts `--limit` and `--max-hours` on the command.
  Generations in the partial from a wider run are no longer scored or counted as generated.
- **LCB scoring had never run on a real leg, and failed three ways.** The worker unpacked three
  argv values where the scorer passes two. The scorer passed a relative path to a worker running in
  another working directory. A rescore of banked generations reported 0 items and the verdict "not
  run" beside a real score. Rescoring saved generations needs no regeneration.
- **hermesagent20 could not reach the engine from its sandbox**, so every scenario read as a
  connection refusal. `scripts/tools/endpoint_bridge.py` forwards the container-visible address to
  the engine's loopback port. `benchlocal-cli` is now resolved, not hardcoded to one host's path.

### Removed
- The v1 writing scoring toolchain from 2.0.0: `scripts/build_scoring_corpus.py`,
  `scripts/score_writing.py`, `scripts/report_scores.py`, `scripts/validate_suite.py`,
  `scripts/lib/reporting.py` and `tests/test_writing_suite.py`. The writing leg generates with
  `bench_writing_generate.py` and scores through `scripts/lib/judge.py`. `scripts/report.py`
  builds the report.
- `docs/plans/`: finished implementation plans. They stay in git history.

### Comparability
- **MATH-500:** scores from the old grader are lower for any model that does not box. The first run
  that showed it was inkling-2-mini on Project Maya: 214/500 (42.8%) under the old grader, 267/500
  (53.4%) under the strict-plus-inline grader, 478/500 (95.6%) under the current one. Regrade older
  runs from their saved outputs with `scripts/tools/regrade_math500.py` before comparing them with a
  run on this grader.

## 2.0.0 (2026-10-20)

Writing benchmark replaced. Pairwise prose ELO is gone.

**Removed**
- `scripts/bench_prose_elo.py` and `data/prose_tasks.json`. Pairwise judging showed
  the first-slot answer winning 75% of decided verdicts, so the ratings were not
  measuring prose quality. No replacement for pairwise ELO: use the suite below.

**Added**
- `data/writing_suite_v1.json`: 138 tasks across 8 categories (xpost 36, xthread 12,
  long_form 12, revision 24, summary 12, craft 12, persuasion 12, copy 18). Per-task
  rubrics with 2/5/8 anchors, scored 1-10 per criterion.
- `scripts/bench_writing_generate.py`: thin generation pipe. One user message, task
  verbatim, temperature 0.7, 16k tokens, no system prompt, no cleaning, no retries.
- `scripts/build_scoring_corpus.py`: strips model identity, assigns opaque IDs,
  seeds the shuffle, writes the key outside the corpus.
- `scripts/score_writing.py`: blind rubric scoring against any endpoint. Records
  judge model and timestamp in the score file; unparseable replies become errors,
  never scores.
- `scripts/report_scores.py`: joins scores to models, reports mean/per-category/
  per-criterion, plus mechanical word and character compliance.
- `scripts/validate_suite.py`: suite schema and rubric validation.
- `scripts/lib/code_exec.py`: subprocess Python test runner.
- `tests/test_writing_suite.py`: 14 tests: suite validation, corpus blinding,
  seeded shuffle, compliance checks, judge parsing.

**Fixed**
- `scripts/lib/model.py`: `chat_url` called `self.rstrip('/')` on a ModelConfig
  instead of the endpoint string, so every request would have crashed.
- `bench_humaneval_plus.py`: called `evalplus.evaluate()` with a signature that does
  not exist, so the benchmark could not run. Replaced with a self-contained
  subprocess test runner. Also stripped the completion's leading indentation, which
  broke every indented HumanEval body.
- `bench_math500.py`: inline imports moved to module level.

**Changed**
- Dependencies down to `sympy` alone (`requests`, `urllib3`, `evalplus`, `astor`
  were unused or replaced).
- README and `skill/SKILL.md` rewritten. Installation and setup are generic: no
  machine names, no internal paths, no private model aliases.
- Requests carry explicit `max_tokens` and `temperature` instead of relying on
  endpoint defaults, so runs are reproducible across providers.
