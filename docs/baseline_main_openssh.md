# Baseline on `main` — `openssh`

Captured on branch `improve/m2-eval-llm-agnostic` (at commit `30ee0ba` of `main`, before any code change).
All metrics on OpenSSH are **SYNTHETIC** or **PSEUDO-labels** (no real ground truth).

## `logpulse.eval.report` output (`openssh`)

| Dataset | Metric | Value | How measured |
|---|---|---|---|
| openssh | Lines parsed / unparsed rate | 655,147 / 0.0000% | profile.json; parse time 32.6 s |
| openssh | Time span; event types (new after freeze) | 28.43 days; 49 (3) | Drain3 learns on train period, frozen, matches the rest |
| openssh | Units (train/val/test) | 2,705 600 s windows (2037/205/463) | chronological 60/20/20 by line time |
| openssh | Vote-any vs PSEUDO-labels P/R/F1 | 0.412 / 0.350 / 0.378 | PSEUDO: failed-login lines (E2,E3,E5,E6,E9,E10,E11,E12,E18,E34,E35,E36,E41) per window >= max(train p95, 20) = 570 |
| openssh | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 0.38 | SYNTHETIC, 50 test units per kind; clean units flagged 0.040; burst by size: 3x_p95 (1716 lines) 1.00, 10x_p95 (5720 lines) 1.00, 30x_p95 (17160 lines) 1.00 |
| openssh | Early flag before burst / chance rate | 0.222 / 0.06 (median lead 15.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| openssh | Agents (no LLM) | 10 findings + 2 signals; critic approved; gate passed True | generated_by=rules |

## Additional CLI / Thresholds / Rerun-diff details

- Frozen thresholds (val 99th percentile / fixed): `D1=1.000`, `D2=14.480`, `D3=54.747`, `D5=0.620`
- Anomalies detected across all splits: `53` of `2,705` units (`Low 37, High 12, Medium 4`)
- `PSEUDO-labels` per-detector test metrics (`463` test units):
  - `D1`: P=0.000, R=0.000, F1=0.000, MCC=-0.028, flagged=8, FA/day=2.08
  - `D2`: P=0.000, R=0.000, F1=0.000, MCC=-0.017, PR-AUC=0.244, flagged=3, FA/day=0.78
  - `D3`: P=1.000, R=0.100, F1=0.182, MCC=0.310, PR-AUC=1.000, flagged=2, FA/day=0.0
  - `D5`: P=0.857, R=0.300, F1=0.444, MCC=0.496, PR-AUC=0.625, flagged=7, FA/day=0.26
  - `vote_any_unsupervised`: P=0.412, R=0.350, F1=0.378, MCC=0.354, flagged=17, FA/day=2.6
  - `vote_2plus_unsupervised`: P=0.333, R=0.050, F1=0.087, MCC=0.115, flagged=3, FA/day=0.52
- `python -m logpulse.eval.rerun_diff --dataset openssh`:
  - `[openssh] rerun diff: 0 tables changed (identical)`

## Reproducibility check vs `docs/PROJECT-CONTEXT.md` §9

- **Identical**: lines parsed (`655,147`), unparsed rate (`0.0000%`), time span (`28.43 days`), event types (`49 (3)`), units (`2,705 600 s windows (2037/205/463)`), `Vote-any vs PSEUDO-labels` (`0.412 / 0.350 / 0.378`), `SYNTHETIC detection rate` (`1.00 / 1.00 / 0.38`, clean `0.040`, burst sizes `1.00 / 1.00 / 1.00`), `Early flag before burst / chance rate` (`0.222 / 0.06 (median lead 15.0 min)`), `Agents (no LLM)` (`10 findings + 2 signals; critic approved; gate passed True`).
- **Differences**:
  - `parse time`: `32.6 s` on this machine vs `12.4 s` in Day 1 §9 (wall-clock timing difference).
  - `Parser GA / PA (2k sample)`: omitted here because `data/samples/openssh/` (2k sample) was not downloaded (`parser_accuracy.json` absent).
