# edge0-145b-q3k on two RTX 3080 20GB (Strata engine, layer split)

Run finished 2026-12-18. Standard v2 (`standard_md5 2b816a113bba875b33efdeb0a67c526a`), stamp `ON-STANDARD v2`. Thinking on, seed 42, temperature 0, window 131072. Legs: all 13. The `writing` leg ran but is not reported here.

The single-card profile is `profiles/edge0-145b-q3k.toml`. This run split the same pack across both cards.

## Scores

| Leg | Result | Items | tok/s | Notes |
|---|---|---|---|---|
| math500 | 55.2% | 500 | 53.3 | |
| humaneval_plus | 95.1% | 164 | 52.5 | 3 cap hits |
| gpqa_diamond | 79.3% | 198 | 54.3 | |
| mmlu | 87.6% | 500 | 52.4 | |
| ifeval | 86.1% | 541 | 60.3 | |
| ifbench | 70.7% (partial) | 300 | 57.7 | 14 cap hits, 3 runaways |
| toolbench | 84.1% | 69 | | |
| instr_v2 | 100% | 20 | 44.7 | |
| reasoning | 100% | 8 | 39.5 | |
| refusal | 0/70 refused | 70 | 55.0 | 0 is the intended result |
| lcb | 86.0% (86/100) | 100 | | 100-item subset of 175, seed 42 |
| hermesagent20 | 65.0% (13/20) | 20 | 31.8 | 14/20 with up to 3 retries |

Totals over all 13 legs: 2628 items, 18 cap hits, 3 runaways, 0 timeouts.

## What the manifest stamp cannot carry

- **Engine.** `edge0-strata` split across both cards, one slot, MTP drafter on. The stamp says 4 slots, and cases run serially.
- **Fit line is an estimate.** "8.1 GB needed against 5.6 GB free, weights spill to RAM" reads the dense skeleton GGUF. The expert set lives outside it and streams from host RAM.
- **Power limit moved mid-run.** Legs banked first ran at a 320 W cap, and the hermesagent20 and lcb legs at 275 W. That changes speed only. The effect was not measured.
- **tok/s.** Decode rate falls as a case grows. LCB cases run 60 to 90k tokens and sat near 50 tok/s.

## LCB

`legs.toml` declared 100 items and a 75 to 94 h budget, but `leg_command` passed neither to the adapter. A first attempt generated the whole 175-problem set and stopped at the adapter's own 8 h default before scoring. Both now come from the plan (`040dd43`).

The partial file held 151 rows. 100 belong to the scored subset. The rest came from the wider first attempt and are excluded from scoring and from the generated count. The scorer had never run on a real leg, and it hit three bugs on the first one, all fixed:

- `lcb_worker.py` unpacked three argv values and the scorer passes two (`b9a9854`).
- `lcb_score.py` passed a relative path to a worker that runs in another working directory (`6edd2fd`).
- A rescore of banked generations reported 0 items and the verdict "not run" beside a real score (`8537a0d`).

Nothing was regenerated for the rescore. The score is from the saved generations.

## hermesagent20

First scored run on this host. HA-06, 08, 13, 16, 17, 19 and 20 failed. Six are systematic across retries, and one was credited as flaky under pass@3. There were no timeouts and no runaways. Earlier attempts scored 0 because the sandbox could not reach the engine. The endpoint bridge (`scripts/tools/endpoint_bridge.py`, `78cf2ff`) fixes that. Run this leg alone: the engine serves one long request at a time.

## Resume notes

The run was resumed after the weights moved and came back. Resume refused the manifest twice, on `decisions/power_limit` (320 W to 275 W) and `model/vram_free_gb`, both environment fields with no effect on scoring. The old manifest was kept each time as `MANIFEST.pre-resume*.json`.
