# Baseline on `main` — `healthapp`

Captured on branch `improve/m2-eval-llm-agnostic` (at commit `30ee0ba` of `main`, before any code change).
All metrics on HealthApp are **SYNTHETIC** or **PROXY** (no real labels).

## `logpulse.eval.report` output (`healthapp`)

| Dataset | Metric | Value | How measured |
|---|---|---|---|
| healthapp | Lines parsed / unparsed rate | 253,394 / 0.0004% | profile.json; parse time 11.7 s |
| healthapp | Time span; event types (new after freeze) | 10.49 days; 194 (26) | Drain3 learns on train period, frozen, matches the rest |
| healthapp | Units (train/val/test) | 1,226 600 s windows (755/259/212) | chronological 60/20/20 by line time |
| healthapp | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 0.06 / 1.00 / 0.24 | SYNTHETIC, 50 test units per kind; clean units flagged 0.040; burst by size: 3x_p95 (20 lines) 0.06, 10x_p95 (30 lines) 0.16, 30x_p95 (90 lines) 1.00 |
| healthapp | Early flag before burst / chance rate | 0.062 / 0.13 (median lead 20.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| healthapp | Agents (no LLM) | 10 findings + 1 signals; critic approved; gate passed True | generated_by=rules |

## Additional CLI / Thresholds / Rerun-diff details

- Frozen thresholds (val 99th percentile / fixed): `D1=1.000`, `D2=13.524`, `D3=38.583`, `D5=0.656`
- Anomalies detected across all splits: `45` of `1,226` units (`Low 21, High 17, Medium 7`)
- `python -m logpulse.eval.rerun_diff --dataset healthapp`:
  - `[healthapp] rerun diff: 0 tables changed (identical)`

## Reproducibility check vs `docs/PROJECT-CONTEXT.md` §9

- **Identical**: lines parsed (`253,394`), unparsed rate (`0.0004%`), time span (`10.49 days`), event types (`194 (26)`), units (`1,226 600 s windows (755/259/212)`), `SYNTHETIC detection rate` (`0.06 / 1.00 / 0.24`, clean `0.040`, burst sizes `0.06 / 0.16 / 1.00`), `Early flag before burst / chance rate` (`0.062 / 0.13 (median lead 20.0 min)`), `Agents (no LLM)` (`10 findings + 1 signals; critic approved; gate passed True`).
- **Differences**:
  - `parse time`: `11.7 s` on this machine vs `4.7 s` in Day 1 §9 (wall-clock timing difference).
  - `Parser GA / PA (2k sample)`: omitted here because `data/samples/healthapp/` (2k sample) was not downloaded (`parser_accuracy.json` absent).
