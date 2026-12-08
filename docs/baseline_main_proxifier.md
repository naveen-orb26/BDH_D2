# Baseline on `main` — `proxifier`

Captured on branch `improve/m2-eval-llm-agnostic` (at commit `30ee0ba` of `main`, before any code change).
All metrics on Proxifier are **SYNTHETIC** or **PROXY** (no real labels).

## `logpulse.eval.report` output (`proxifier`)

| Dataset | Metric | Value | How measured |
|---|---|---|---|
| proxifier | Lines parsed / unparsed rate | 21,329 / 0.0000% | profile.json; parse time 1.4 s |
| proxifier | Time span; event types (new after freeze) | 96.33 days; 12 (0) | Drain3 learns on train period, frozen, matches the rest |
| proxifier | Units (train/val/test) | 3,346 5 s windows (2594/504/248) | chronological 60/20/20 by line time |
| proxifier | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 0.30 | SYNTHETIC, 50 test units per kind; clean units flagged 0.080; burst by size: 3x_p95 (20 lines) 1.00, 10x_p95 (20 lines) 1.00, 30x_p95 (30 lines) 1.00 |
| proxifier | Early flag before burst / chance rate | 0.667 / 0.494 (median lead 3.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| proxifier | Agents (no LLM) | 10 findings + 5 signals; critic approved; gate passed True | generated_by=rules |

## Additional CLI / Thresholds / Rerun-diff details

- Frozen thresholds (val 99th percentile / fixed): `D1=1.000`, `D2=1.209`, `D3=59.868`, `D5=0.659`
- Anomalies detected across all splits: `82` of `3,346` units (`High 29, Low 28, Medium 25`)
- `python -m logpulse.eval.rerun_diff --dataset proxifier`:
  - `[proxifier] rerun diff: 0 tables changed (identical)`

## Reproducibility check vs `docs/PROJECT-CONTEXT.md` §9

- **Identical**: lines parsed (`21,329`), unparsed rate (`0.0000%`), time span (`96.33 days`), event types (`12 (0)`), units (`3,346 5 s windows (2594/504/248)`), `SYNTHETIC detection rate` (`1.00 / 1.00 / 0.30`, clean `0.080`, burst sizes `1.00 / 1.00 / 1.00`), `Early flag before burst / chance rate` (`0.667 / 0.494 (median lead 3.0 min)`), `Agents (no LLM)` (`10 findings + 5 signals; critic approved; gate passed True`).
- **Differences**:
  - `parse time`: `1.4 s` on this machine vs `0.5 s` in Day 1 §9 (wall-clock timing difference).
  - `Parser GA / PA (2k sample)`: omitted here because `data/samples/proxifier/` (2k sample) was not downloaded (`parser_accuracy.json` absent).
