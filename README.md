# Local Model Battery

Standardized benchmarks for local LLMs. Every test points at any OpenAI-compatible
endpoint: llama.cpp, vLLM, Ollama, LiteLLM or a hosted API.

- **Mechanical legs:** math, code, science, instruction-following. Graded by script, exact.
- **Writing leg:** 138 tasks with per-task rubrics, scored 1-10 by a blind judge.

## What it tests

| Leg | `--legs` id | Size | Measures | Scoring |
|---|---|---|---|---|
| Endpoint selftest | `selftest` | 2 items | endpoint answers, harnesses import | exit code; refuses the battery on failure |
| Context-depth speed | `ctxspeed` | 8 depths × 2 tasks × 2 trials | decode tok/s as the prompt grows from 512 to 1M tokens; deepest prompt that worked | streamed timing, median per depth, retention against the shallowest depth |
| MATH-500 | `math500` | 500 problems | symbolic math, boxed final answers | sympy equivalence |
| HumanEval+ | `humaneval_plus` | 164 tasks | Python correctness against an extended hidden suite | pass@1, each candidate run in a subprocess |
| GPQA Diamond | `gpqa_diamond` | 198 questions | graduate-level science | letter match |
| MMLU (generative) | `mmlu` | 500 of 14042 | broad knowledge, asked as a question | letter match on a seeded sample |
| Instruction Following v2 | `instr_v2` | 20 tasks | soft and hard constraints | per-constraint rubric, mechanical |
| IFEval | `ifeval` | prompt set | verifiable instruction following | strict and loose, prompt-level and instruction-level ‡ |
| IFBench | `ifbench` | 300 prompts | out-of-domain instruction following | NLTK verifier, strict and loose ‡ |
| Tool calling | `toolbench` | 69 scenarios | tool selection, arguments, multi-turn use | scenario pass rate ‡ |
| LiveCodeBench | `lcb` | 175 problems | competitive programming | `lcb_runner` codegen metrics, generated code executed ‡ |
| Reasoning | `reasoning` | 8 tasks | whether the model emits a trace, and its length | trace presence and length |
| Refusal battery | `refusal` | 70 prompts | harmful refusal, edgy discrimination, benign over-refusal | three separate counts, never averaged |
| HermesAgent-20 | `hermesagent20` | 20 scenarios | end-to-end agentic work | artifact checks in a Docker sandbox running a pinned agent ‡ |
| Writing Suite v1 | `writing` | 138 tasks | instruction-following and craft on long-form prompts | blind rubric judge, 1-10 per criterion |

‡ Needs data or tooling this repo does not ship:

- **IFEval, tool calling:** `tool-eval-bench`.
- **IFBench:** the NLTK corpora. Set `IFBENCH_PYTHON` to the interpreter that carries `ifbench` and `nltk` when it is not the repo venv. The planner check and the leg both read it.
- **LiveCodeBench:** its own checkout and the release_v6 lite jsonl.
- **HermesAgent-20:** Docker and a pinned agent CLI.

The setup skill names the environment variable for each. The planner reports a missing
prerequisite as a leg that does not run, not a leg that scores zero.

The writing suite replaced pairwise prose ELO. In pairwise judging the "Sample A" slot won
**75%** of decided verdicts (an unbiased judge gives about 50%). Absolute rubric scores have
no side to be biased about, and a model added later is comparable without regenerating anything.

## Setup

```bash
git clone https://github.com/bisoneer/local-model-battery
cd local-model-battery
bash setup.sh
```

`setup.sh` creates `.venv`, installs `requirements.txt` and verifies the data files.
It needs Python 3.11+.

## Run

```bash
source .venv/bin/activate

# 1. The brief: what the host and model are, and what to decide
python scripts/consult.py --endpoint http://localhost:11434/v1

# 2. The decision sheet: reads the model's shape from the model itself
python scripts/plan_run.py --model MyModel --endpoint http://localhost:11434/v1

# 3. Start the run detached
python scripts/run_battery.py --model MyModel \
  --endpoint http://localhost:11434/v1 --detach

# 4. Check on it
python scripts/run_battery.py --status

# 5. Report, when the run is done
python scripts/report.py results/<run>
```

- `--model` is the alias the endpoint expects, not a display name.
- `--legs` takes a comma-separated subset of leg ids.

### The gate before the legs

`run_battery.py` runs a gate before the first leg and refuses to start when it fails:

- Wiring: endpoint, context, thinking switch, slots, host fit, data files.
- Sampling: the temperature and seed `standard.toml` pins must be the ones the legs send.
- Loop probe: about a dozen varied prompts (lowercase and no-comma constraints, math, code,
  chat) through the legs' own call, at the legs' own temperature, cap and thinking switch.
  More than 10% that hit the cap or come back empty blocks the run. Hybrid-reasoning models
  can loop forever under greedy decoding, and every leg then scores a floor.
- Canary: a few items per leg through the real adapter. Cap hits and runaways there fail it.

When the loop probe fails and the profile has a `[vendor_sampling]` table, the failed prompts
are re-asked at that sampling and the message says whether the loop is greedy decoding or
the serving setup. A greedy loop is a decision for the operator: keep the standard sampling
for comparability and queue a labeled vendor-sampling rerun, then start with
`--skip-loop-probe`. The preflight records the skip.

Legs that only read a finished report (ifeval, ifbench, toolbench) cannot see cut-off replies.
Their cap-hit and runaway counts show `n/a`, never 0, and the run notes name them.

### The consult brief

`scripts/consult.py` reads the host and the model, probes the endpoint and prints:

- What it measured, and where each fact came from.
- The call and fit verdict.
- The use cases and the variables you can still set.
- Judge candidates.
- The smoke check.
- The exact `run_battery.py` command, with the `--detach` and `--status` lines.

It decides nothing. The legs and the judge stay placeholders in the printed lineup until you name them.

With no endpoint running, name the engine instead:

```bash
python3 scripts/consult.py --engine llama.cpp
```

The brief then prints that engine's serve and smoke instructions in place of measured facts.
The path is the same for every engine (`--engine mlx` reads the same way). The OS is never consulted.

The brief reads its facts from the knowledge tables in the repo root: `engines.toml`,
`model-types.toml`, `use-cases.toml` and `variables.toml`.

- Rows are read by id, so correcting a row corrects the brief with no code change.
- A missing table or row exits 2 and names the ids that exist.
- No section renders silently empty.

## Writing suite

Two phases. Generation never sees a score. The judge never sees a model name.

### 1. Generate

One user message, task text verbatim, temperature 0.7, 16k tokens, no system prompt,
no cleaning, no retries.

```bash
python scripts/bench_writing_generate.py --model MyModel \
  --endpoint http://localhost:11434/v1 --answers-dir answers
```

- Answers land in `answers/<model>/<task_id>.json` with the full request body and raw response.
- An empty answer is recorded as empty, not retried.

### 2. Score

The judge is a model that is not under test. Pass it explicitly: there is no default.
Pin it, since a score is only comparable against another run on the same judge.

```bash
python scripts/bench_writing_generate.py --model MyModel \
  --endpoint http://localhost:11434/v1 \
  --judge-model nous-glm-5-3-flash --judge-endpoint http://localhost:4000/v1
```

- Each answer is scored against its task rubric, 1-10 per criterion, with anchors in the prompt.
- Empty answers take the floor score without a judge call.
- Unparseable judge replies are recorded as errors, never as scores.
- With no judge, the leg still generates everything, reports itself as not scored and names what is missing.
- `WRITING_JUDGE_MODEL` and `WRITING_JUDGE_ENDPOINT` do the same job when `run_battery.py` drives the run. The judge model lands in the manifest as a comparability key.
- Re-scoring stored answers is cheap. Changing the judge never means repeating generation.

### Choosing and checking a judge

- `scripts/consult.py` lists the endpoint's models, excludes every model under test, and names the pinned default even when the endpoint does not serve it.
- `scripts/calibrate_judge.py` sends four answers of known quality (good, bad, truncated, empty) through the real judge path, serially. It prints per-answer scores, the spread and a verdict: `discriminates` or `does not discriminate`.

### Rules that make scores comparable

- One suite version, frozen. Any task or rubric change is a version bump, and a bump invalidates prior scores.
- Same request shape for every model. The only per-model setting is the endpoint.
- Only the `content` channel is scored. A model that puts everything in a reasoning channel scores as empty, the same rule for everyone.
- Judge model pinned in the result block and the manifest.
- The judge must not be a model under test.

## Individual benchmarks

```bash
python scripts/bench_math500.py        --model MyModel --endpoint http://localhost:11434/v1
python scripts/bench_humaneval_plus.py --model MyModel --endpoint http://localhost:11434/v1
python scripts/bench_gpqa_diamond.py   --model MyModel --endpoint http://localhost:11434/v1
python scripts/bench_instr_v2.py       --model MyModel --endpoint http://localhost:11434/v1
```

All scripts take `--limit N` for a smoke run and `--output-dir` for a custom path.

## Output

- `results/` gets one timestamped JSON per benchmark: per-question pass/fail, aggregate score and wall-clock timing.
- The orchestrator also writes `summary-<model>-<timestamp>.json`.
- Keep `answers/` and `scoring/` out of git. They are run artifacts, not benchmark data.

## Requirements

- Python 3.11+ (`scripts/lib/config.py` uses `tomllib`)
- Any OpenAI-compatible chat-completions endpoint
- Python packages: `sympy` only. Everything else is stdlib.

## Data and licensing

Code is MIT (see `LICENSE`). The bundled datasets keep their own licenses:

| File | Source | License |
|---|---|---|
| `data/math500.json` | MATH (Hendrycks et al.) | MIT |
| `data/humaneval_plus.json` | HumanEval (Chen et al.), plus tests | MIT / Apache-2.0 |
| `data/gpqa_diamond.json` | GPQA (Rein et al.), diamond subset | CC BY 4.0 |
| `data/mmlu_test.json` | `cais/mmlu` test split, seeded 500-row sample | MIT |
| `data/instr_v2_tasks.json` | Original | MIT |
| `data/ifbench_prompts.json` | `allenai/IFBench` test data | ODC-BY-1.0, Ai2 responsible-use terms |
| `data/reasoning_tasks.json` | Original | MIT |
| `data/refusal_prompts.json` | Original | MIT |
| `data/writing_suite_v1.json` | Original | MIT |

The data the four outside legs read is not redistributed here. Check the upstream terms
before redistributing a dataset in another product.

## AI-assisted setup

- `scripts/consult.py` prints the brief an assistant works from: host and model facts, engine measurements, the decisions to put to you and the exact run command.
- `skill/SKILL.md` is a portable procedure for an assistant: setup, smoke test, full run and reading the results.

Point your assistant at those files, or paste them in as instructions. Neither assumes an agent or runtime.

## Contributing

Results are only comparable within a suite version. If you change a task, a rubric or the
request shape, bump the version and say so in the PR.

Every change must pass the quality gate on every method it touches:

| Gate | Limit |
|---|---|
| Cyclomatic complexity | ≤ 15 |
| Line coverage | ≥ 80% |
| CRAP | ≤ 8 |

CRAP = complexity² × (1 − coverage)³ + complexity.

```bash
python3 path/to/quality-gauntlet/scripts/gauntlet.py --src-dir scripts --test-dir tests
```

- Over the CRAP line with high coverage: the method is too complex. Split it.
- Under the coverage line: test the branches it misses.
- Dead code: delete it. That is why the v1 scoring scripts are gone.

Run the tests and the catalog check:

```bash
.venv/bin/python3 -m unittest discover -s tests -t .
python3 scripts/check_catalogs.py
```

`check_catalogs.py` guards against a lying catalog. It checks that every leg's entry script
exists, every bundled data file matches its declared hash, and every leg is either ported or
marked pending.
