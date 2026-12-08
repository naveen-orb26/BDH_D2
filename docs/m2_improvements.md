# Milestone 2 Improvements (`improve/m2-eval-llm-agnostic`)

Summary of all tasks (`C0`–`C6`), baseline vs post-change numbers, files touched, and honest negative results.
Local raw datasets: `openssh`, `healthapp`, `proxifier`. Absent datasets (`bgl`, `hdfs`, `windows`): marked `TBD (data not available)` for real runs and verified via synthetic test fixtures only.

---

## Task C0 — Component and Window Diagnostics
- **What changed & why:** Audited distinct components, split unit counts, templates with `>= 20` occurrences, and High-severity burst counts/sizes across local datasets to test whether Milestone 3's rules (`shared component`, `Granger on top 20 event types`) are feasible.
- **Files touched:** `docs/dataset_diagnostics.md`.
- **Key numbers:**
  - `openssh`: `1` component (`sshd`), `2,037 / 205 / 463` (`600 s`), `29` templates `>= 20`, `9` High bursts all / `4` test (PROXY, size `[1,1,1,1]`); `10` pseudo-label bursts in test (PSEUDO).
  - `healthapp`: `35` components (median `17` per High window), `755 / 259 / 212` (`600 s`), `66` templates `>= 20`, `16` High bursts all / `4` test (PROXY, sizes `[1,2,1,1]`).
  - `proxifier`: `52` components (median `1` per High window), `2,594 / 504 / 248` (`5 s`), `6` templates `>= 20`, `24` High bursts all / `8` test (PROXY, sizes `[1,1,1,1,1,1,2,1]`).
  - `bgl`, `hdfs`, `windows`: `TBD (data not available)`.
- **What did NOT work / negative findings:**
  - OpenSSH has only `1` component (`sshd`), so Milestone 3's shared-component filter provides zero discrimination.
  - Proxifier has only `6` templates with `>= 20` occurrences (not 20), and `5 s` windows are sparse over `96.33` days.

---

## Task C1 — Strict Early-Warning Evaluation
- **What changed & why:** The old `early_signals()` counted any flag within 60 minutes across all splits on unlabelled sets, inflating chance rates (`0.494` on Proxifier) and conflating inside-burst windows. Added reusable `logpulse/eval/early_warning.py` (burst-onset only, inside-burst excluded, `D5` / `vote_2plus` / `vote_any` separated, window-based `horizon_windows=6`, `minutes_to_windows` warning on fractional ratios, lag-1 persistence baseline, bootstrap 95% CI with `seed=42`, and loud future-leakage assertions) and wired it into `logpulse/eval/evaluator.py` while keeping old `early_signals()` for comparison.
- **Files touched:** `logpulse/eval/early_warning.py`, `logpulse/eval/evaluator.py`, `tests/test_early_warning.py`.
- **Before vs After (`horizon_windows = 6`, test split):**

| Dataset | Target Type | Before (`early_signals`: rate / chance / lead) | After (`D5` rate / chance) | After (`vote_2plus` rate / chance) | After (`vote_any` rate / chance / 95% CI / persistence) | Verdict |
|---|---|---|---|---|---|---|
| **openssh** | Old: PROXY all splits; New: **PSEUDO** test (`10` bursts) | `0.222 / 0.06` (`15.0 min`) | `0.000 / 0.0135` | `0.000 / 0.0271` | `0.000 / 0.1016` (CI `[-0.1309, -0.0744]`, pers `0.000`) | **no early-warning value demonstrated** (`low-confidence`) |
| **healthapp** | **PROXY** test (`4` bursts, circular) | `0.062 / 0.13` (`20.0 min`) | `0.000 / 0.0725` | `0.000 / 0.0000` | `0.250 / 0.1546` (CI `[-0.1932, 0.6002]`, lead `20.0 min`, pers `0.000`) | **no early-warning value demonstrated** (CI crosses 0, `4` bursts) |
| **proxifier** | **PROXY** test (`8` bursts, circular) | `0.667 / 0.494` (`3.0 min`) | `0.375 / 0.0377` (CI `[0.0663, 0.7123]`, lead `0.25 min`, pers `0.125`) | `0.000 / 0.0000` | `0.750 / 0.3515` (CI `[0.0485, 0.6695]`, lead `0.42 min`, pers `0.375`) | Positive lift (`low-confidence`: `8` bursts; circular PROXY) |
| **bgl** | Real (fixtures only) | `0.649 / 0.735` (`37.5 min`, Day 1) | TBD (data not available) | TBD (data not available) | TBD (data not available); fixture passes & leakage check collapses shifted metric | TBD (data not available) |

- **What did NOT improve:** Under strict burst-onset evaluation on the held-out test split, neither `openssh` (independent `PSEUDO` target) nor `healthapp` (`PROXY`) shows statistically reliable early-warning value above chance.

---

## Task C2 — Walk-Forward Drift Evaluation, Drift Diagnostics & Periodic Drain3 Re-Learning
- **What changed & why:** Added rolling walk-forward slice generator & evaluator (`logpulse/eval/walkforward.py`) for Milestone 3 `predict.py` and BGL drift recovery, a real drift diagnostic (`logpulse/eval/drift.py` writing `drift_timeline.parquet` + `drift_summary.json` + UI expander in `logpulse/ui/app.py`), and a default-OFF `DRAIN_PERIODIC_RELEARN = False` experiment in `config.py` / `drift.py`.
- **Files touched:** `logpulse/common/config.py`, `logpulse/eval/walkforward.py`, `logpulse/eval/drift.py`, `logpulse/ui/app.py`, `tests/test_c2_walkforward_drift.py`.
- **Results:**
  - **Local real drift diagnostics (`train` vs `test`):**
    - `openssh`: `JSD = 0.149259`, `TVD = 0.374937`, `Cosine dist = 0.239030`, test new-event line rate `0.000733` (`1.73%` of test units).
    - `healthapp`: `JSD = 0.007527`, `TVD = 0.063512`, `Cosine dist = 0.003510`, test new-event line rate `0.003934` (`3.30%` of test units).
    - `proxifier`: `JSD = 0.031574`, `TVD = 0.046351`, `Cosine dist = 0.002865`, test new-event line rate `0.0` (`0` new templates).
  - **BGL walk-forward & periodic Drain3 re-learning:** Verified on synthetic drift fixtures (`walkforward` adapts to shifted `E2 -> E3` failures where static 60/20/20 `SUP` degrades; periodic re-learning reduces novel-template rate from `1.0` to `< 1.0` after shift); real BGL results: `TBD (data not available)`.

---

## Task C3 — Thin-Split Threshold Calibration
- **What changed & why:** Added configurable `UNLABELLED_CALIBRATION` (`"val"`, `"train"`, `"cv_train_val"`) and `UNLABELLED_PERCENTILE` (`0.99` default) in `config.py`, `detect/run.py`, and `eval/calibration.py`. Labelled sets (`hdfs`, `bgl`) remain locked to best val F1. Note: Windows is a ~2M-line slice (`val = 61` units, low confidence) and is absent locally (`TBD`).
- **Files touched:** `logpulse/common/config.py`, `logpulse/detect/run.py`, `logpulse/eval/calibration.py`, `tests/test_c3_calibration.py`.
- **Before vs After on `healthapp` (real, `val = 259`, `train = 755`, `test = 212`):**

| Calibration | Percentile | Clean Flag Rate | Test Tail Flagged Fraction | Volume x5 | Burst `3x_p95` (20) | Burst `10x_p95` (30) | Burst `30x_p95` (90) |
|---|---|---|---|---|---|---|---|
| `val` **(baseline & kept default)** | `0.99` | `0.040` | `0.0519` | `0.24` | `0.06` | `0.16` | `1.00` |
| `train` | `0.99` | `0.040` | `0.0425` | `0.24` | `0.04` | `0.06` | `1.00` |
| `cv_train_val` | `0.99` | `0.040` | `0.0425` | `0.24` | `0.04` | `0.12` | `1.00` |
| `val` | `0.95` | `0.080` | `0.1368` | `0.38` | `1.00` | `1.00` | `1.00` |
| `train` | `0.95` | `0.080` | `0.1415` | `0.36` | `1.00` | `1.00` | `1.00` |
| `cv_train_val` | `0.95` | `0.080` | `0.1368` | `0.36` | `1.00` | `1.00` | `1.00` |

- **What did NOT improve:** At `0.99`, neither `train` nor `cv_train_val` improved HealthApp `3x_p95` burst detection (`0.04` vs `0.06` baseline), and lowering to `0.95` only improved burst detection by nearly tripling the test-tail flagged fraction (`5.19% -> 13.68–14.15%`). **Kept default `val @ 0.99`.** `windows` real run: `TBD (data not available)`.

---

## Task C4 — Experimental HDFS Session-Prefix Prototype
- **What changed & why:** Implemented `logpulse/eval/session_prefix.py` (marked `experimental=True`) scoring blocks from first `k in {3, 5, 10}` events and computing median events/seconds before session end at first correct flag.
- **Files touched:** `logpulse/eval/session_prefix.py`, `tests/test_c4_session_prefix.py`.
- **Results:** Verified on synthetic HDFS block fixtures (`SUP` `k=5` `F1 >= 0.8` with positive lead before session end; `D2` `k=5` `PR-AUC = 0.725`). Real `hdfs` results: `TBD (data not available)`.

---

## Task C5 — LLM-Agnostic Agent Layer & Generalized Gate
- **What changed & why:** Refactored `logpulse/agents/llm.py` to support env-var-only `LLM_MODEL`, `LLM_FALLBACK_MODELS`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`, `LLM_TEMPERATURE`, optional provider imports with non-crashing fallbacks, remote IP/hostname masking (skipping `ollama:`), and Pydantic structured output with JSON-in-text + 1 repair retry. Generalized `FactIndex` (`validator.py`), `critic.py`, and `gate.py` over a list of facts sections with `register_section()`, recorded `generated_by`, `model_used`, `fallbacks_tried`, `agent_latencies_s`, and per-agent rejection counts in `findings.json`, trace JSONL, `eval/report.py`, and `ui/app.py`.
- **Files touched:** `.env.example`, `logpulse/agents/{llm,state,validator,orchestrator,parser_agent,log_analysis,critic,gate,graph}.py`, `logpulse/eval/report.py`, `logpulse/ui/app.py`, `tests/test_agents.py`.
- **Verification:** Offline deterministic fake chat models verified masking (raw IPs/hostnames hidden from remote, kept for `ollama:`), missing-package fallback chain, malformed JSON repair retry, `with_structured_output`, invented-number rejection by Critic/Gate -> rules fallback, and `facts_day2` multi-section extension. On local `openssh`, `healthapp`, `proxifier` (no LLM configured), `generated_by=rules`, `critic` approved (`0` revisions), `gate` passed (`0` rejections), `rerun_diff` = `0 tables changed (identical)`.

---

## Task C6 — Documentation Sync
- **Files touched:** `docs/PROJECT-CONTEXT.md` (§0, §9 re-run rows from `logpulse.eval.report`, §10 decision log), `docs/m2_improvements.md`.
