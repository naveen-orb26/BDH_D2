# LogPulse (`BDH_D2`) — Codebase Understanding

> Grounded strictly in the files read and commands executed on branch `improve/m2-eval-llm-agnostic` (starting from `main` commit `30ee0ba`).
> Local raw data available: `openssh`, `healthapp`, `proxifier` (`b15d2/data`). Absent locally: `bgl`, `hdfs`, `windows`.

---

## 1. What the Project Does & End-to-End Flow

**One-paragraph summary:**
LogPulse is a deterministic-first, multi-agent log anomaly detection and investigation system across six LogHub system types (`hdfs`, `bgl`, `windows`, `healthapp`, `openssh`, `proxifier`). Each dataset is processed independently into its own vertical bundle (`artifacts/<dataset>/` and `data/processed/<dataset>/`): raw log lines are split by a dataset-specific regex adapter, variable tokens are masked, Drain3 learns event templates on the chronological first 60% of lines (then freezes to classify later lines into known `E*` or new `N*` templates), events are chunked into sessions (HDFS) or fixed-width time windows into a uniform `counts.parquet` matrix, four unsupervised detectors (`D1`, `D2`, `D3`, `D5`) plus supervised LightGBM (`SUP` on labelled sets) score every unit with thresholds frozen on validation, and SHAP + counterfactuals + raw log lines are attached as hashed evidence. On top, a horizontal LangGraph workflow (`Orchestrator -> Parser -> Log Analysis -> Critic -> Code gate`) drafts grounded findings from a `facts.json` whitelist and enforces via code that no LLM output invents numbers or evidence IDs, falling back to deterministic rules whenever an LLM is unavailable or fails validation, with a read-only DuckDB + Streamlit dashboard for exploration.

### End-to-End Stage Mapping

| Stage | Primary File(s) & Function(s) |
|---|---|
| 0. Config & IDs | `logpulse/common/config.py` (`DATA_DIR`, `SPLIT`, `SEED`), `logpulse/common/schema.py` (column lists & Pydantic models), `logpulse/common/ids.py` (`anomaly_id`, `evidence_id`) |
| 1. Acquisition / Indexing | `logpulse/ingest/download.py` (`prepare_sample`, `prepare_raw`, `prepare_index`, `build_line_index`) |
| 2. Header Parsing & Drain3 Templating | `logpulse/ingest/adapters/__init__.py` (`get_adapter`, `regex_frame`, `finish`, `roll_years`) + 6 dataset adapters; `logpulse/ingest/parser.py` (`parse_dataset`, `pass1_stage`, `pass2_templates`, `mask`, `categorise`, `rule_name`) |
| 3. Profiling | `logpulse/ingest/profile.py` (`build_profile`) |
| 4. Chunking & Baseline | `logpulse/detect/features.py` (`build_units`, `choose_window`, `split_of`) |
| 5. Detection, Voting & Evidence | `logpulse/detect/registry.py`, `d1_new_event.py`, `d2_count_distance.py`, `d3_spike.py`, `d5_iforest.py`, `supervised.py`; `logpulse/detect/run.py` (`run_detection`, `pick_threshold`, `collect_lines`, `write_manifest`) |
| 6. Explainability (XAI) | `logpulse/xai/shap_explain.py` (`shap_values`, `top_k`), `logpulse/xai/counterfactual.py` (`greedy`), `logpulse/detect/run.py` (`explain_counterfactual`) |
| 7. Evaluation & Repeatability | `logpulse/eval/evaluator.py` (`evaluate`, `evaluate_labelled`, `pseudo_labels_openssh`), `logpulse/eval/inject.py` (`run_injection`), `logpulse/eval/parser_accuracy.py` (`evaluate_parser`), `logpulse/eval/rerun_diff.py` (`table_hash`, `diff`), `logpulse/eval/report.py` (`rows`) |
| 8. Multi-Agent Pipeline | `logpulse/agents/graph.py` (`build_graph`, `run_agents`), `state.py`, `orchestrator.py`, `parser_agent.py`, `log_analysis.py`, `critic.py`, `gate.py`, `validator.py`, `tools.py`, `llm.py` |
| 9. Dashboard & Sharing | `logpulse/ui/app.py` (Streamlit 7-tab app via DuckDB `logpulse/ingest/store.py`), `share.ps1` (ngrok / cloudflared tunnel with `LOGPULSE_SHARE=1`) |
| 10. CLI Entrypoint | `logpulse/cli.py` (`main`, `COMMANDS`) |

---

## 2. Directory Tree & Per-File Purpose

```text
BDH_D2 (b15d2)/
├── .claude/launch.json                 # Local Streamlit launch config (127.0.0.1:8501)
├── .env.example                        # Template env vars (LOGPULSE_DATA, LLM_MODEL, API keys, NGROK_AUTHTOKEN)
├── .gitignore                          # Ignores .env, .venv/, __pycache__/, *.pyc, data/, artifacts/, runs/, archives
├── .streamlit/config.toml              # Streamlit server address (127.0.0.1), headless=true, light theme
├── CLAUDE.md                           # Assistant instructions, phases, hard rules
├── README.md                           # Setup, CLI commands, ngrok sharing guide, layout
├── requirements.txt                    # Pinned Python packages (pandas, pyarrow, duckdb, drain3, sklearn, lightgbm, shap, langgraph, langchain-core, streamlit, plotly, pydantic, python-dotenv)
├── share.ps1                           # PowerShell launcher for read-only Streamlit + ngrok/cloudflare tunnel
├── log_analysis_day1.ipynb             # Day 1 exploration notebook (21 cells; read cell headers only)
├── Milestone1/
│   ├── bosch_m1.ipynb                  # Early Milestone 1 notebook (18 cells; read cell headers only)
│   ├── Milestone1_Exploration.ipynb    # Extended Milestone 1 exploration notebook (42 cells; read cell headers only)
│   ├── LogPulse – System Architecture.docx  # Binary architecture document (skipped)
│   └── Milestone1_overview.png         # Binary overview image (skipped)
├── docs/
│   ├── PROJECT-CONTEXT.md              # Single source of truth: architecture, datasets, §9 results, §10 decisions, §13 glossary
│   ├── baseline_main_healthapp.md      # Baseline report on main for healthapp (Part A)
│   ├── baseline_main_openssh.md        # Baseline report on main for openssh (Part A)
│   └── baseline_main_proxifier.md      # Baseline report on main for proxifier (Part A)
├── logpulse/
│   ├── __init__.py                     # Package marker
│   ├── cli.py                          # CLI dispatcher (`download`, `parse`, `profile`, `chunk`, `parser-accuracy`, `detect`, `evaluate`, `analyse`, `all`)
│   ├── common/
│   │   ├── config.py                   # Paths (`DATA_DIR`, `RAW_DIR`, `PROCESSED_DIR`, `SAMPLES_DIR`, `ARTIFACTS_DIR`, `RUNS_DIR`), `SEED=42`, `SPLIT=(0.6,0.2,0.2)`
│   │   ├── ids.py                      # Deterministic SHA-1 hashes: `stable_hash`, `anomaly_id` (`A-...`), `evidence_id` (`EV-...`)
│   │   └── schema.py                   # Parquet column constants & Pydantic models (`Evidence`, `Anomaly`, `AnomalyReport`, `Finding`, `Findings`, etc.)
│   ├── ingest/
│   │   ├── download.py                 # Zenodo/LogHub downloader, streaming Windows truncation, `.lineidx.npy` byte-offset indexer
│   │   ├── parser.py                   # Two-pass streaming parser, token masking, Drain3 learn/freeze/match, rule naming/categorisation
│   │   ├── profile.py                  # Builds `profile.json` via DuckDB (counts, span, out-of-order, duplicates, labels)
│   │   ├── store.py                    # Read-only DuckDB helpers (`connect`, `query`, `read_table`) and indexed `get_raw_lines`
│   │   └── adapters/
│   │       ├── __init__.py             # `get_adapter`, `regex_frame`, `finish`, `roll_years`
│   │       ├── bgl.py                  # BGL adapter (line labels `-` vs alert, epoch fallback)
│   │       ├── hdfs.py                 # HDFS adapter (block ID extraction `blk_...`, `anomaly_label.csv`)
│   │       ├── healthapp.py            # HealthApp adapter (handles unpadded 2018 dates)
│   │       ├── openssh.py              # OpenSSH adapter (no year/level, `ASSUMED_YEAR=2017`)
│   │       ├── proxifier.py            # Proxifier adapter (`EXTRA_MASKS` for sizes/duration, `ASSUMED_YEAR=2016`)
│   │       └── windows.py              # Windows CBS adapter (first 2M lines)
│   ├── detect/
│   │   ├── features.py                 # `build_units`, `choose_window`, `units.parquet`, `counts.parquet`, train baseline & `chunking.json`
│   │   ├── registry.py                 # Whitelist of allowed detectors (`D1`, `D2`, `D3`, `D5`, `SUP`)
│   │   ├── d1_new_event.py             # D1: count of lines matching post-freeze `N*` templates
│   │   ├── d2_count_distance.py        # D2: PCA residual squared distance on `log1p(counts)`
│   │   ├── d3_spike.py                 # D3: max robust z-score across `n_lines` and `n_error`
│   │   ├── d5_iforest.py               # D5: IsolationForest `-score_samples` on `log1p(counts)`
│   │   ├── supervised.py               # SUP: LightGBM binary classifier on `log1p(counts)` (labelled sets only)
│   │   └── run.py                      # Fits detectors, freezes val thresholds, votes, builds evidence/SHAP/counterfactuals, writes `manifest.json`
│   ├── xai/
│   │   ├── shap_explain.py             # `TreeExplainer` signed SHAP values for `D5` and `SUP`
│   │   └── counterfactual.py           # Greedy step-wise reduction to train median until score < threshold
│   ├── eval/
│   │   ├── splits.py                   # Reads `split.json` and summarizes unit/label counts per split
│   │   ├── evaluator.py                # Test-split evaluation (labelled, synthetic injection, OpenSSH pseudo-labels)
│   │   ├── inject.py                   # Count-table synthetic injection (`error_burst`, `unseen_event`, `volume_spike`)
│   │   ├── parser_accuracy.py          # Grouping accuracy (GA) and parsing accuracy (PA) on LogHub 2k samples
│   │   ├── rerun_diff.py               # Compares `manifest.json` vs `manifest.prev.json` table hashes & thresholds
│   │   └── report.py                   # Formats `PROJECT-CONTEXT.md` §9 Markdown table from saved JSONs
│   ├── agents/
│   │   ├── state.py                    # `AgentState` TypedDict + `event()` trace record helper
│   │   ├── llm.py                      # `get_llm()`, `mask_text()`, `call_json()` (single LLM entry point)
│   │   ├── tools.py                    # Read-only agent tools (`profile`, `get_anomalies`, `get_raw_lines`, `explain_shap`, `counterfactual`, etc.)
│   │   ├── orchestrator.py             # Plan validator (`DEPENDS`) + replan logic (`MAX_REPLANS=2`)
│   │   ├── parser_agent.py             # Checks `outputs_ready` / parse rate >= 99%, runs pipeline if missing, optional LLM layout/naming
│   │   ├── log_analysis.py             # Builds `facts.json` (investigate top-K, early signals, affected components, eval) + drafts findings
│   │   ├── critic.py                   # Validates numbers/IDs via `FactIndex`, overclaim regex, severity match, recomputed `n_lines`
│   │   ├── gate.py                     # Final deterministic check via `FactIndex`; falls back to rules summary on failure; writes `findings.json`
│   │   ├── validator.py                # `FactIndex`: extracts numbers (up to 4 decimals) & `EV-`/`A-` IDs from `facts` and checks text
│   │   └── graph.py                    # Compiles LangGraph `StateGraph` with `InMemorySaver` and writes `runs/<dataset>_*.jsonl`
│   ├── mcp/
│   │   └── __init__.py                 # Empty Day 2 placeholder
│   └── ui/
│       └── app.py                      # Streamlit 7-tab dashboard (`Profile`, `Timeline`, `Anomalies`, `Findings`, `Evaluation`, `Agent trace`, `Glossary`)
└── tests/
    ├── __init__.py
    └── test_agents.py                  # Critic + code gate tests (requires `artifacts/openssh/facts.json`)
```

**Files skipped during reading:**
- Binary / image / Office files: `Milestone1/LogPulse – System Architecture.docx`, `Milestone1/Milestone1_overview.png`.
- Raw log data & generated runtime artifacts: `data/` (`HealthApp.log`, `Proxifier.log`, `SSH.log`, `data/processed/*`, `data/raw/*`), `artifacts/`, `runs/`, `.venv/`.
- Large `.ipynb` outputs/embedded images in `log_analysis_day1.ipynb`, `Milestone1/bosch_m1.ipynb`, `Milestone1/Milestone1_Exploration.ipynb` (cell count and cell headers were inspected programmatically).

---

## 3. Data Flow & Artifact Contracts

| Stage / Artifact | Path (relative to `DATA_DIR` or `ROOT`) | Schema / Key Fields | Written By | Read By |
|---|---|---|---|---|
| Raw log + index | `data/raw/<ds>/<RAW_FILE>`, `<RAW_FILE>.lineidx.npy` | Raw text lines; `int64` byte offsets every 10,000 lines | `ingest/download.py` (`prepare_raw`, `build_line_index`) | `ingest/parser.py` (`iter_lines`), `ingest/store.py` (`get_raw_lines`), `agents/tools.py` (`sample_lines`) |
| Staging Parquet (temp) | `data/processed/<ds>/_staging.parquet` | `line_no`, `ts`, `component`, `level`, `session_id`, `label`, `masked` | `ingest/parser.py` (`pass1_stage`) | `ingest/parser.py` (`pass2_templates`, then unlinked) |
| Frozen Drain3 + Cache | `artifacts/<ds>/drain3_frozen.bin`, `template_cache.parquet`, `split.json`, `parse_stats.json`, `adapter.json` | Cache: `masked (large_string)`, `template_id (large_string)`; `split.json`: `train_end`, `val_end`, `rule` | `ingest/parser.py` (`pass2_templates`, `parse_dataset`) | `ingest/profile.py`, `detect/features.py`, `eval/splits.py`, `detect/run.py` |
| Events Parquet | `data/processed/<ds>/events.parquet` | `line_no (int64)`, `ts (timestamp[us])`, `component (string)`, `level (string)`, `template_id (string)`, `session_id (string)`, `label (int8)`, `file (string)` | `ingest/parser.py` (`pass2_templates`) | `ingest/profile.py`, `detect/features.py`, `detect/run.py` (`collect_lines`), `agents/log_analysis.py` (`affected_components`) |
| Templates Parquet | `data/processed/<ds>/templates.parquet` | `template_id`, `text`, `count (int64)`, `first_seen (timestamp[us])`, `name`, `category`, `named_by` | `ingest/parser.py` (`pass2_templates`) | `ingest/profile.py`, `detect/features.py`, `detect/run.py`, `eval/inject.py`, `eval/evaluator.py`, `agents/tools.py`, `ui/app.py` |
| Profile JSON | `data/processed/<ds>/profile.json` | Counts, `unparsed_rate`, span, `top_components`, `levels`, `event_categories`, `top_templates`, `out_of_order_lines`, `duplicate_events`, `split`, `notes` | `ingest/profile.py` (`build_profile`) | `eval/report.py`, `agents/tools.py` (`profile`), `ui/app.py` |
| Units & Counts | `data/processed/<ds>/units.parquet`, `counts.parquet` | `units`: `unit_id`, `unit_type`, `start`, `end`, `n_lines`, `n_error`, `n_warn`, `n_new_templates`, `label (int8)`, `split`; `counts`: `unit_id` + `int32` cols per `template_id` | `detect/features.py` (`build_units`) | `detect/run.py`, `eval/*`, `agents/tools.py`, `agents/log_analysis.py`, `ui/app.py` |
| Chunking & Baseline | `artifacts/<ds>/chunking.json`, `baseline_templates.parquet` | `window_s`, `per_split`, `window_table`, `baseline`; `baseline_templates`: `template_id`, `train_median`, `train_mean`, `train_p95`, `train_presence` | `detect/features.py` (`build_units`) | `detect/run.py`, `eval/inject.py`, `eval/report.py`, `agents/tools.py`, `ui/app.py` |
| Scores, Models & Thresholds | `data/processed/<ds>/scores.parquet`, `artifacts/<ds>/models.pkl`, `thresholds.json` | `scores`: `unit_id`, `D1`, `D2`, `D3`, `D5`, (`SUP`), `z_n_lines`, `z_n_error`, `split`, `label`, `fired_*`, `error_spike` | `detect/run.py` (`run_detection`) | `eval/evaluator.py`, `eval/inject.py`, `agents/tools.py`, `ui/app.py` |
| Anomalies & Evidence | `data/processed/<ds>/anomalies.parquet`, `evidence.parquet` | `anomalies`: `anomaly_id`, `unit_id`, `start`, `end`, `detectors (list<string>)`, `score (double)`, `severity`, `reason`, `evidence_ids (list<string>)`; `evidence`: `evidence_id`, `kind`, `ref`, `summary` | `detect/run.py` (`run_detection`) | `agents/tools.py`, `agents/log_analysis.py`, `agents/critic.py`, `ui/app.py` |
| SHAP & Counterfactual | `data/processed/<ds>/shap.parquet`, `counterfactual.parquet` | `shap`: `anomaly_id`, `model`, `template_id`, `value`, `count`; `counterfactual`: `anomaly_id`, `detector`, `steps (json)`, `score_before`, `score_after`, `threshold`, `reached_normal` | `detect/run.py` + `xai/shap_explain.py` + `xai/counterfactual.py` | `agents/tools.py` (`explain_shap`, `counterfactual`), `ui/app.py` |
| Manifests | `artifacts/<ds>/manifest.json`, `manifest.prev.json` | `dataset`, `seed`, `detectors`, `thresholds`, `hashes` (16-char SHA-1 of 8 parquet tables) | `detect/run.py` (`write_manifest`) | `eval/evaluator.py` (`detectors`), `eval/rerun_diff.py` (`diff`) |
| Evaluation JSON | `data/processed/<ds>/evaluation.json` | `split_rule`, `labelled` (if labelled), `synthetic`, `pseudo` (openssh) | `eval/evaluator.py` (`evaluate`) | `eval/report.py`, `agents/tools.py`, `ui/app.py` |
| Facts & Findings & Trace | `artifacts/<ds>/facts.json`, `data/processed/<ds>/findings.json`, `runs/<ds>_*.jsonl` | `facts.json`: whitelisted numbers/summaries; `findings.json`: `Findings` schema + `early_signals_summary`, `anomaly_counts`, `critic`, `gate`; `runs/*.jsonl`: event stream | `agents/log_analysis.py` (`facts.json`), `agents/gate.py` (`findings.json`), `agents/graph.py` (`trace`) | `eval/report.py`, `tests/test_agents.py`, `ui/app.py` |

---

## 4. Detectors (`D1`, `D2`, `D3`, `D5`, `SUP`)

All detectors are registered in `logpulse/detect/registry.py` (`DETECTORS`), fit on `counts[tr]` (train split only) with `ctx = {"seed": 42, "units": units, "units_train": units[tr]}` inside `logpulse/detect/run.py` (`run_detection`), and thresholds are frozen on `val` via `pick_threshold()` and saved to `artifacts/<ds>/thresholds.json`.

| ID | File | Inputs | Score Definition | Threshold Selection (Val Only) | Known Behaviour |
|---|---|---|---|---|---|
| **D1** | `logpulse/detect/d1_new_event.py` | `counts` columns starting with `N` | Sum of counts of `N*` (post-freeze novel) templates in the unit | Labelled: best `f1_score` over `qs >= 1` (`1.0` included). Unlabelled: fixed `1.0` ("any line of a new event type") | Exact catch for `unseen_event` synthetic injection (`1.00`); noisy on datasets with natural template drift (e.g. BGL in Day 1 §9: P=0.103) |
| **D2** | `logpulse/detect/d2_count_distance.py` | `log1p(counts)` | Squared L2 reconstruction residual of PCA retaining 95% train variance (`1 <= k <= min(20, ncols-1)`) | Labelled: best val F1 over 400 quantiles `[0, 0.999]`. Unlabelled: `quantile(s_val, 0.99)` | Strong on structured session mixes (HDFS Day 1 F1=0.890); can miss pure volume scaling if ratios stay near subspace |
| **D3** | `logpulse/detect/d3_spike.py` | `units["n_lines"]`, `units["n_error"]` | `max(z_n_lines, z_n_error)` where `z = (x - train_median) / max(1.4826 * train_MAD, 1.0)` | Labelled: best val F1 over `qs >= 3.5`. Unlabelled: `max(quantile(s_val, 0.99), 3.5)` | Catches large volume/error bursts; `error_spike` triggers `High` severity when `fired_D3 & (z_n_error >= thr) & (n_error > 0)` |
| **D5** | `logpulse/detect/d5_iforest.py` | `log1p(counts)` | `-IsolationForest.score_samples(...)` (`n_estimators=200`, `max_samples=min(256, len(X_train))`, `random_state=42`, `n_jobs=1`) | Labelled: best val F1. Unlabelled: `quantile(s_val, 0.99)` | Explained via `shap.TreeExplainer`; best precision on BGL (Day 1 P=0.988) and highest pseudo-label F1 on OpenSSH (`0.444`) |
| **SUP** | `logpulse/detect/supervised.py` | `log1p(counts)` + `units_train["label"]` | `LGBMClassifier(..., n_estimators=300, lr=0.05, num_leaves=31, min_child_samples=10, deterministic=True).predict_proba[:, 1]` | Labelled only (`NEEDS_LABELS=True`): best val F1 (skipped if train has single class) | Near-perfect on HDFS (Day 1 F1=0.992), degrades under drift on BGL (Day 1 F1=0.155) |

**Vote & Severity (`logpulse/detect/run.py` lines 104-136):**
- Unit is flagged if `fired.any(axis=1)`.
- `High`: `len(dets) >= 2` OR `error_spike[uid]`.
- `Medium`: 1 detector fired and `max(score / threshold) >= 1.5`.
- `Low`: 1 detector fired with ratio `< 1.5`.
- Unit score in `anomalies.parquet` = `min(max(score / threshold), 10.0)` rounded to 3 decimals.

---

## 5. Splits, Window-Size Rule, Labels, Pseudo-Labels & Synthetic Injection

- **Chronological splits (`logpulse/ingest/parser.py` `pass2_templates`, `logpulse/detect/features.py` `split_of`):**
  - Cut times computed from parsed timestamps using DuckDB `quantile_disc(ts, 0.6)` (`train_end`) and `quantile_disc(ts, 0.8)` (`val_end`), saved in `artifacts/<ds>/split.json`.
  - Lines with `ts < train_end` train Drain3; `units` are assigned `train` (`start < train_end`), `val` (`start < val_end`), or `test`. Never shuffled.
- **Window-size rule (`logpulse/detect/features.py` `choose_window`):**
  - `hdfs` uses `unit_type="session"` grouped by `blk_-?\d+` (`SESSION_DATASETS = {"hdfs"}`).
  - All other datasets try `WINDOW_CANDIDATES = [3600, 1800, 900, 600, 300, 60, 30, 15, 10, 5]` seconds in descending order, selecting the **largest** window with `>= 200` (`MIN_UNITS_PER_SPLIT`) non-empty units in each of `train`, `val`, `test` (and for `LABELLED`, `anomaly_ratio <= 0.10` per split; fallback `5` s if none qualify).
  - Measured local windows: `openssh = 600 s`, `healthapp = 600 s`, `proxifier = 5 s`.
- **Labels & Pseudo-labels:**
  - Real labels: `hdfs` (`anomaly_label.csv` via `load_block_labels` in `adapters/hdfs.py`) and `bgl` (first token `!= "-"` in `adapters/bgl.py`).
  - OpenSSH rule pseudo-labels (`logpulse/eval/evaluator.py` `pseudo_labels_openssh`): templates matching `Failed password|authentication failure|Invalid user` (case-insensitive) summed per window; positive if count `>= max(train p95, 20)` (`= 570` on local OpenSSH run, giving 20 positives in 463 test windows).
- **Synthetic injections (`logpulse/eval/inject.py` `run_injection`):**
  - Samples up to `N_PER_KIND = 50` test units (`seed = 42`, normal-only if labelled) at the **count-table** level (not raw lines) and evaluates with frozen models and thresholds:
    - `error_burst`: adds `max(20, 3 * train_p95(n_error))` lines (and also sweeps `3x`, `10x`, `30x`) of the most frequent `E*` error-category template to `counts`, `n_lines`, `n_error`.
    - `unseen_event`: adds column `N_INJECTED = 5`, increments `n_lines += 5` and `n_new_templates += 1` (only `D1` can detect by design).
    - `volume_spike`: multiplies `counts`, `n_lines`, and `n_error` by `5`.

---

## 6. Agents, Critic, Code Gate, `facts.json` & Trace

Graph compiled in `logpulse/agents/graph.py` (`build_graph`) using `StateGraph(AgentState)` with `InMemorySaver()`.

| Node | File & Function | State Fields Read / Written | Tools Used | Limits | Rules vs LLM Path |
|---|---|---|---|---|---|
| **Orchestrator** | `orchestrator.py` (`orchestrator`, `route`) | Reads `done`, `error`, `replans`, `goal`, `dataset`, `no_llm`, `plan`; writes `plan`, `replans`, `error`, `trace` | `plan_ok(plan, done)` vs `DEPENDS` | `MAX_REPLANS = 2`; `recursion_limit = 30` | Rules: `DEFAULT_PLAN = ["parser", "log_analysis", "critic", "gate"]`. LLM: `call_json` proposes `{"plan": [...]}`; rejected back to default if `plan_ok` fails |
| **Parser** | `parser_agent.py` (`parser_agent`, `_llm_steps`) | Reads `dataset`, `no_llm`, `done`; writes `parser_report`, `done`, `error`, `trace` | `outputs_ready`, `profile`, `sample_lines`, `test_layout`, `run_pipeline` | `MIN_PARSE_RATE = 0.99`; max 3 regex retries; template names `<= 6` words, no digits | Rules: verifies outputs exist (else runs full pipeline) & parse rate >= 0.99. LLM: proposes regex if rate < 0.99; proposes short names for top 10 templates saved to `template_names_llm.json` |
| **Log Analysis** | `log_analysis.py` (`log_analysis`, `build_facts`, `investigate`, `early_signals`, `affected_components`) | Reads `dataset`, `verdict`, `critic_issues`, `facts`, `drafts`, `no_llm`, `done`; writes `facts`, `drafts`, `drafted_by`, `verdict`, `done`, `error`, `trace` | `profile`, `detector_registry`, `thresholds`, `get_anomalies`, `get_anomaly_report`, `compare_to_baseline`, `get_raw_lines`, `get_evidence`, `evaluation` | `TOP_K = 10` (test split first); `MAX_CALLS_PER_ANOMALY = 8`; `LOOKBACK_MIN = 60` | Rules: `rules_drafts(facts)` formats deterministic templates. LLM: `llm_drafts(model, facts)` asks `call_json` to write findings from `facts`. On `verdict == "revise"`, replaces flagged findings with rules version |
| **Critic** | `critic.py` (`critic`, `route_after_critic`, `fact_index`) | Reads `dataset`, `facts`, `drafts`, `critic_rounds`, `done`; writes `verdict`, `critic_issues`, `critic_rounds`, `done`, `error`, `trace` | `FactIndex`, `recompute_stat` | Max `2` rounds (`rounds < 2` -> `"revise"`, else `"approved"`) | Pure code checks: unknown numbers/IDs (`FactIndex`), `OVERCLAIM` regex (`causes/proves/definitely/will fail/...`), severity word mismatch, recomputed `n_lines != facts`. Does **not** actually invoke LLM |
| **Code Gate** | `gate.py` (`gate`) | Reads `dataset`, `facts`, `drafts`, `drafted_by`, `critic_rounds`, `verdict`, `error`, `done`; writes `findings`, `gate`, `done`, `trace` | `fact_index`, `build_facts`, `rules_drafts` | Final non-bypassable gate | Runs `FactIndex.check(text, evidence_ids)` on all findings; if any fail or upstream `error` exists, replaces all drafts with `rules_drafts(facts)` and sets `generated_by = "rules (gate fallback)"`; writes `findings.json` |

- **`facts.json` construction (`log_analysis.py` `build_facts`):** Writes `artifacts/<ds>/facts.json` containing `dataset`, `profile` subset, `units` summary, `detectors` (description + threshold rounded to 3 decimals), `anomaly_counts`, `top_anomalies` (up to 10 investigated reports with `baseline`, `evidence`, `shap_top`, `counterfactual`, `raw_lines_sample`, `evidence_ids`), `early_signals`, `affected_components`, and `evaluation` summary.
- **Number & ID validation (`validator.py` `FactIndex`):** Recursively extracts all ints/floats and regex-matched numeric strings from `facts` (rounded at precisions `0..4`) plus valid `EV-[0-9a-f]{10}` and `A-[0-9a-f]{12}` IDs from Parquet; rejects any finding with an unseen number, unseen ID, or empty `evidence_ids`.
- **Trace format (`state.py`, `graph.py`):** Written to `runs/<ds>_<timestamp>.jsonl` and `runs/<ds>_latest.jsonl`, one JSON object per line with `{"t": <epoch_s>, "node": ..., "action": ..., ...}`.

---

## 7. Current LLM Integration (`logpulse/agents/llm.py`)

- **Model selection:** `model_name()` reads only `os.environ.get("LLM_MODEL") or None`. `get_llm()` calls `from langchain.chat_models import init_chat_model` and returns `init_chat_model(name, timeout=60, max_retries=0, temperature=0)`, catching all exceptions and returning `None`.
- **Packages & env vars referenced:** Imports `langchain.chat_models.init_chat_model` (note: `langchain` is **not** in `requirements.txt`, only `langchain-core==1.9.2` is) and `langchain_core.messages.{HumanMessage, SystemMessage}`. Only `LLM_MODEL` is read in `llm.py` (`LOGPULSE_DATA` is read in `common/config.py`, `LOGPULSE_SHARE` in `ui/app.py`, `NGROK_AUTHTOKEN` in `share.ps1`).
- **Masking & retries:** `mask_text()` replaces IPv4 (`_IP`) with `<IP>` and domains ending in `com|net|org|edu|hk|cn|io|local|lan|internal` (`_HOST`) with `<HOST>` before sending `HumanMessage` in `call_json()`. `call_json()` retries once (`for _ in range(2)`) and extracts `{...}` via regex `re.search(r"\{.*\}", out, re.S)`.
- **Where `generated_by` is set:**
  - `log_analysis.py` line 232-235 sets `drafted_by` to `"rules"`, `f"llm:{llm.model_name()}"`, or `"rules (llm failed)"`.
  - `gate.py` lines 19, 25, 34 copies `state.get("drafted_by", "rules")`, or overrides to `"rules (gate fallback)"` on gate failure, and persists it in `Findings.generated_by` (`data/processed/<ds>/findings.json`).

---

## 8. CLI Commands, Pipeline, Tests & Dashboard

- **Pipeline CLI (`logpulse/cli.py`):**
  - `.venv\Scripts\python -m logpulse.cli all --dataset <name|all>` runs `parse -> profile -> chunk -> detect -> evaluate -> analyse` (`--no-llm` supported on `analyse` and `all`; `--sample` and `--max-lines` on `parse`).
  - Individual subcommands: `download`, `parse`, `profile`, `chunk`, `parser-accuracy`, `detect`, `evaluate`, `analyse`, `all`.
- **Evaluation & repeatability scripts:**
  - `.venv\Scripts\python -m logpulse.eval.report` (prints §9 Markdown table).
  - `.venv\Scripts\python -m logpulse.eval.rerun_diff --dataset <name|all>` (compares `manifest.json` vs `manifest.prev.json`).
- **Tests:**
  - `.venv\Scripts\python -m pytest tests -q` (or `.venv\Scripts\python -m tests.test_agents`). Currently 2 tests in `tests/test_agents.py`.
- **Dashboard & sharing:**
  - `.venv\Scripts\streamlit run logpulse/ui/app.py` (localhost `127.0.0.1:8501`).
  - `powershell -ExecutionPolicy Bypass -File share.ps1` (starts Streamlit with `LOGPULSE_SHARE=1` and opens ngrok/cloudflare tunnel).

---

## 9. Evaluation Report & Local Reproducibility

`docs/PROJECT-CONTEXT.md` §9 was generated by `python -m logpulse.eval.report` (`logpulse/eval/report.py`), which reads `profile.json`, `parser_accuracy.json`, `chunking.json`, `evaluation.json`, and `findings.json` per dataset.

**Reproducibility check on this machine (from Part A baselines):**
- On `openssh`, `healthapp`, and `proxifier`, all data counts, template counts, unit/split counts, frozen thresholds, OpenSSH pseudo-label P/R/F1/MCC/PR-AUC, synthetic injection rates, early-signal rates/chance/median lead, and agent findings/verdict counts reproduced **identically** to `PROJECT-CONTEXT.md` §9.
- `logpulse.eval.rerun_diff` printed `0 tables changed (identical)` for all three datasets.
- **Differences observed locally:**
  1. Parse wall-clock time is machine-dependent (`healthapp`: `11.7 s` vs `4.7 s`; `openssh`: `32.6 s` vs `12.4 s`; `proxifier`: `1.4 s` vs `0.5 s`).
  2. `Parser GA / PA (2k sample)` rows are absent because `data/samples/` (`parser_accuracy.json`) was not downloaded.
  3. `hdfs`, `bgl`, and `windows` rows are absent because those three datasets are not present locally.

---

## 10. Discrepancies, Bugs, Dead Code & Risky Assumptions

1. **`langchain` package missing from `requirements.txt` (`llm.py` vs `PROJECT-CONTEXT.md` §0):** `llm.py` imports `from langchain.chat_models import init_chat_model`, but `requirements.txt` only lists `langchain-core==1.9.2` and `langgraph==1.2.25`. Without `langchain` installed, `get_llm()` catches `ModuleNotFoundError` and silently falls back to `None`.
2. **LLM usage & Day 1 presentation claim vs code (`PROJECT-CONTEXT.md` §0, §4, §13.7):** Code implements `llm.py` (`init_chat_model`), `orchestrator` plan proposal, `parser_agent` layout/naming, and `log_analysis` drafting, **not** true ReAct tool-calling loops:
   - `PROJECT-CONTEXT.md` §4 and `CLAUDE.md` describe Parser and Log Analysis as "ReAct" deciding grouping, window size, and detectors, whereas in code `parser_agent.py` runs `run_pipeline()` deterministically and `log_analysis.py` runs `investigate()` deterministically (fixed 3 tool calls per anomaly), calling `llm.call_json()` only once at the end to phrase findings.
   - `critic.py` docstring says `LLM (if any) can add "overstated" notes`, and its trace logs `"llm": llm.model_name()`, but `critic()` never calls `llm.get_llm()` or `llm.call_json()`.
3. **`early_signals()` scope bug on unlabelled datasets (`logpulse/agents/log_analysis.py` lines 68-98):**
   - On `LABELLED` datasets, `targets`, `warn`, and `others` are filtered to `split == "test"`.
   - On unlabelled datasets, `targets = an[an["severity"] == "High"]` and `warn = an[an["severity"] != "High"]` span **all splits (`train + val + test`)**, and `others` uses all non-target units across all splits. Also `targets` uses detector-derived `High` flags, making the unlabelled target circular.
4. **Revise loop does not update `drafted_by` (`logpulse/agents/log_analysis.py` lines 218-229):** When Critic sends `verdict == "revise"`, `log_analysis` replaces bad items with rules text, but `drafted_by` stays `"llm:<model>"`. If all items were replaced by rules, `findings.json` still reports `generated_by: "llm:<model>"`.
5. **Hostname masking gap (`logpulse/agents/llm.py` line 13):** `_HOST` only matches TLDs in `com|net|org|edu|hk|cn|io|local|lan|internal`; internal hostnames like `LabSZ` (OpenSSH) or `server01.corp` are not masked. Also `call_json()` masks even if the model is local (`ollama:`).
6. **Window-boundary / split leakage edge case (`detect/features.py` `split_of` vs `ingest/parser.py`):** `split_of` assigns a window to `train` if `start < train_end`, even if the window spans across `train_end` and contains post-freeze `N*` templates or test-period lines.
7. **Empty counterfactual DataFrame risk (`detect/run.py` line 201):** `pd.DataFrame(cf_rows).to_parquet(...)` lacks explicit `columns=[...]` (unlike `shap_rows`), which would fail or write a zero-column Parquet if `cf_rows` is empty.
8. **Unused UI query (`logpulse/ui/app.py` line 205):** `an = tools.get_anomalies(ds, top_k=20)` is executed in the Anomalies tab and never used.
9. **Dead / unimplemented references:** `logpulse/detect/d4_ngram.py` is listed in `CLAUDE.md` layout (cut on Day 1); `logpulse/mcp/__init__.py` is empty; `tests/test_agents.py` requires pre-generated `artifacts/openssh/facts.json` (fails on a fresh clone before `cli all --dataset openssh`) and has a docstring `SyntaxWarning` (`\S`).
10. **Default `DATA_DIR` discrepancy:** `PROJECT-CONTEXT.md` header references `E:\BGSW\data`, while `logpulse/common/config.py` defaults to `D:\bosch\data` when `LOGPULSE_DATA` is unset.

---

## 11. Where Milestone 3 (Day 2) Plugs In (Design Only)

### Checkpointer & Existing Read-Only Tools
- **Checkpointer:** `logpulse/agents/graph.py` (`build_graph`) currently compiles with `langgraph.checkpoint.memory.InMemorySaver` (installed via `langgraph-checkpoint==4.3.2`). `langgraph-checkpoint-sqlite` is **not** installed and **not** in `requirements.txt`. Moving to SQLite persistence only requires adding `langgraph-checkpoint-sqlite` and swapping `InMemorySaver()` in `graph.py`.
- **Existing read-only tools ready to back an MCP server (`logpulse/agents/tools.py`):**
  `outputs_ready(dataset)`, `profile(dataset)`, `detector_registry(dataset)`, `thresholds(dataset)`, `evaluation(dataset)`, `get_anomalies(dataset, top_k, split, severity)`, `get_evidence(dataset, evidence_id)`, `get_raw_lines(dataset, evidence_id, limit)`, `compare_to_baseline(dataset, unit_id)`, `recompute_stat(dataset, unit_id, metric)`, `explain_shap(dataset, anomaly_id, model)`, `counterfactual(dataset, anomaly_id)`, `get_anomaly_report(dataset, anomaly_id)`, `sample_lines(dataset, n)`, `test_layout(dataset, pattern, n)`.

### Plug-In Map for Milestone 3 Components

| Planned Milestone 3 Component | Extends / Connects To | What Already Exists | Conflicts / Considerations |
|---|---|---|---|
| `logpulse/xai/timeline.py` | Reads `units.parquet`, `anomalies.parquet`, `counts.parquet`, `templates.parquet` (parallels `ui/app.py` `timeline()` & `top_event_types()`) | `ui/app.py` already queries `units` + `anomalies` + `counts` via DuckDB (`ingest/store.py`) | Keep Parquet single-writer rule; `timeline.py` should stay pure read-only and reusable by both Correlation agent and `ui/app.py` |
| `logpulse/xai/causal.py` | Reads `counts.parquet` + `units.parquet` + `events.parquet`; complements `xai/shap_explain.py` | `counts.parquet` has per-unit template counts; `events.parquet` has `component` | `statsmodels` / `tigramite` are **not** in `requirements.txt`. Also note OpenSSH has only **1** component (`sshd`), and Proxifier/HealthApp/OpenSSH template counts above >=20 occurrences vary widely (see C0 diagnostics) |
| `logpulse/detect/predict.py` | Extends `detect/` alongside `supervised.py` and `xai/shap_explain.py`; imports `eval/early_warning.py` & `eval/walkforward.py` | `supervised.py` (LightGBM pattern), `shap_explain.py` (`TreeExplainer`), `log_analysis.py` (`early_signals`) | Session datasets (`hdfs`) are not time-ordered fixed windows (`early_signals` currently skips `session` units); must enforce strict chronological lookahead without leakage |
| **Correlation / Prediction / Advisor agents** | New nodes in `agents/` + registered in `agents/orchestrator.py` (`STEPS`, `DEPENDS`, `DEFAULT_PLAN`) and `agents/graph.py` | `orchestrator.py` dependency check, `AgentState` in `state.py`, `FactIndex` in `validator.py` | `orchestrator.py` `STEPS`/`DEPENDS` and `gate.py`/`critic.py` section lists (`["top_anomalies", "early_signals"]`) are hardcoded today — Task C5 generalizes `critic`/`gate` to a list of facts sections (`facts_day2`) |
| `facts_day2` | Extends `artifacts/<dataset>/facts.json` or adds a second facts payload validated by `critic.py` & `gate.py` | `artifacts/<ds>/facts.json` + `validator.py` (`FactIndex`) | `FactIndex` takes one `facts` dict today; needs multi-section support so Day 2 predictions/causal chains/runbook scores pass the same numeric/ID code gate |
| `knowledge/runbooks/` + BM25 | New directory + read-only tool in `agents/tools.py` for Advisor agent | None yet (no BM25 library in `requirements.txt`; pure-Python or `rank-bm25` needed) | Must withhold answers when evidence is weak and attach `EV-*` / runbook IDs validated by the code gate |
| LangGraph `interrupt` approval | Wired in `agents/graph.py` around Advisor proposed actions + `ui/app.py` | `InMemorySaver` checkpointer is already passed to `g.compile(...)` in `graph.py` | `InMemorySaver` loses interrupted threads if Streamlit/CLI restarts; production resume across UI reloads needs `langgraph-checkpoint-sqlite` |
| `logpulse/mcp/server.py` | Wraps read-only tools in `agents/tools.py` + new Day 2 tools | Empty `logpulse/mcp/__init__.py` and all 15 read-only functions in `agents/tools.py` | `mcp` SDK package is not in `requirements.txt`; `tools.py` functions return DataFrames (`get_anomalies`) or Pydantic (`AnomalyReport`) so MCP wrappers must serialize cleanly to JSON |
