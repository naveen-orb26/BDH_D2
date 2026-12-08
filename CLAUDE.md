# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# LogPulse

You are helping a team at the Bosch BGSW AI Hackathon (7–8 Dec 2026).
**Read `docs/PROJECT-CONTEXT.md` first.** It is the source of truth: problem, architecture, datasets, evaluation rules, plan.
If this file and PROJECT-CONTEXT.md disagree, stop and ask.
**Architecture LOCKED v1.0 (14:25 Mon).** Do not redesign. Propose changes; the team decides.

## How to work with us
- We go **step by step**. Work only on the current phase (see "Phases"). When its "Done when" list is met, stop, summarise what you built, and wait.
- Keep code simple and readable. The team must be able to explain every line to judges. Prefer plain pandas/DuckDB/scikit-learn over clever abstractions.
- After each step, tell us in 3–5 lines: what you built, how to run it, and what it printed (real numbers).
- Ask before adding a dependency or changing a contract in `logpulse/common/`.

## What we are building (short)
Multi-agent log intelligence (**not multimodal**). Principle: **agents decide, tools compute, code gates.**
- **Agents (horizontal, LangGraph):** Orchestrator, Parser, Log Analysis, Critic (Day 1); Correlation, Prediction, Advisor (Day 2).
- **System bundles (vertical):** one per dataset in `artifacts/<dataset>/`, holding the adapter config, frozen Drain3 state, baseline, thresholds and trained models. Every tool takes `dataset=` and loads only that bundle. Never pool datasets.
- **Datasets:** `hdfs`, `bgl` (labelled) · `windows`, `healthapp`, `openssh`, `proxifier` (unlabelled).

Pipeline per dataset:
`raw file → adapter (split header/message) → Drain3 templates → events.parquet → chunk (session or time window) → count table → baseline + detectors (+ LightGBM if labelled) → anomalies + evidence + SHAP + counterfactual → agents → findings`

## Commands (Windows, Python 3.11, venv in `.venv`)
Always use the venv executables; there is no lint/format config.
```powershell
.venv\Scripts\pip install -r requirements.txt                      # setup (copy .env.example to .env first)
.venv\Scripts\python -m logpulse.cli all --dataset openssh          # parse -> profile -> chunk -> detect -> evaluate -> correlate -> analyse
.venv\Scripts\python -m logpulse.cli correlate --dataset openssh    # Day 2 tools: grid, incidents, causal, Hawkes, prediction, graph
.venv\Scripts\python -m logpulse.cli <download|parse|profile|chunk|parser-accuracy|detect|evaluate|correlate|analyse> --dataset <name|all>
.venv\Scripts\python -m logpulse.cli parse --dataset proxifier --sample   # LogHub 2k sample only
.venv\Scripts\python -m logpulse.cli analyse --dataset bgl --no-llm       # agents only (seconds), forced rules path
.venv\Scripts\python -m logpulse.eval.report                         # results table for PROJECT-CONTEXT §9
.venv\Scripts\python -m logpulse.eval.rerun_diff --dataset openssh   # after running detect twice: must print "identical"
.venv\Scripts\streamlit run logpulse/ui/app.py                       # dashboard on 127.0.0.1:8501 (preview config: "logpulse-ui" in .claude/launch.json)
```
Tests (`tests/test_agents.py`, `tests/test_day2.py`) read `artifacts/openssh/facts.json`, so run `correlate` and `analyse --dataset openssh` first (pytest is not installed; each file also runs as a module):
```powershell
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python -m pytest tests/test_agents.py::test_validator_rejects_invented_number -q
.venv\Scripts\python -m tests.test_agents        # same checks without pytest; re-run `analyse` afterwards
.venv\Scripts\python -m tests.test_day2          # Granger = statsmodels, Skeptic refutes a weak edge, UNSUPERVISED marking
```
`all` for every dataset takes ~20 min (mostly HDFS). Data comes from `download` or from a teammate's copied `data\` + `artifacts\`.

## Repo layout
```
logpulse/
  common/     schema.py (Pydantic + table columns), config.py (paths, seeds, DATASETS, LABELLED), ids.py (stable hashes)
  ingest/     adapters/{hdfs,bgl,windows,healthapp,openssh,proxifier}.py, parser.py, store.py (DuckDB read side),
              profile.py, download.py
  detect/     features.py (units + counts), d1_new_event.py, d2_count_distance.py, d3_spike.py,
              d5_iforest.py, supervised.py, registry.py, run.py        (d4_ngram was cut)
  xai/        shap_explain.py, counterfactual.py, (Day 2) causal.py, timeline.py
  agents/     llm.py, state.py, tools.py, orchestrator.py, parser_agent.py, log_analysis.py,
              critic.py, gate.py, validator.py, graph.py
  mcp/        (Day 2) server.py — not written yet
  ui/         app.py
  eval/       splits.py, evaluator.py, inject.py, parser_accuracy.py, rerun_diff.py, report.py
  cli.py      python -m logpulse.cli <command> --dataset <name|all>
$LOGPULSE_DATA/raw/<dataset>/        raw logs            (default D:\bosch\data; set in .env)
$LOGPULSE_DATA/processed/<dataset>/  parquet + profile.json + findings.json
$LOGPULSE_DATA/samples/              LogHub 2k samples + ground-truth templates
artifacts/<dataset>/        (repo root) drain3 state, thresholds, models, run manifest, facts.json (gitignored)
runs/                       agent traces (JSONL), share-mode logs
docs/PROJECT-CONTEXT.md
```

## How the pieces connect
- **Paths:** every module gets paths from `common/config.py` (`processed()`, `artifacts()`, `raw()`); never build paths elsewhere. Adding a dataset means adding it to `DATASETS` (and `LABELLED` if it has labels) plus an adapter.
- **Detectors** are plain modules with `NAME`, `NEEDS_LABELS`, `DESCRIPTION`, `fit(X_train, ctx)` and `score(model, X, ctx)`. `detect/registry.py` is the only list agents may pick from; `detect/run.py` fits on train, picks thresholds on val, votes severity, writes anomalies/evidence/SHAP/counterfactuals and the run manifest.
- **Agents:** `agents/graph.py` wires Orchestrator → Parser → Log Analysis → Critic (≤2 revise loops) → Gate. Log Analysis writes `artifacts/<ds>/facts.json` (the only source of numbers); Critic/`validator.py` check drafts against it; the Gate writes `findings.json` and falls back to a rules-only summary if any number or evidence ID is unsupported. Agents read data only through `agents/tools.py`.
- **UI:** local Streamlit only (127.0.0.1), reads outputs read-only. No hosting or public sharing (team decision, 8 Dec); `share.ps1` is unused.

## Data contracts (in `logpulse/common/schema.py`; frozen in Phase 0)
`data/processed/<dataset>/`
- `events.parquet`: line_no, ts, component, level, template_id, session_id (nullable), label (nullable: 0/1), file
- `templates.parquet`: template_id, text, count, first_seen, name (nullable), category (nullable), named_by (llm|rules|none)
- `units.parquet`: unit_id, unit_type (session|window), start, end, n_lines, n_error, n_warn, n_new_templates, label (nullable), split (train|val|test)
- `counts.parquet`: unit_id × template_id counts (wide)
- `anomalies.parquet`: anomaly_id, unit_id, start, end, detectors (list), score, severity (High|Medium|Low), reason, evidence_ids (list)
- `evidence.parquet`: evidence_id, kind (log_lines|template|window_stats|shap|counterfactual), ref (file + line range or query), summary
- `profile.json`, `findings.json` (dataset_profile, top_anomalies, early_signals, affected_components, evaluation, generated_by)

Tools return an `AnomalyReport` (Pydantic): anomaly + evidence + shap_top_k + counterfactual. Day 2 adds causal + prediction.

## Hard rules
1. **The LLM never produces a number.** Every number in agent output must exist in the facts JSON; `agents/validator.py` enforces this.
2. **Deterministic:** fixed Drain3 config, `random_state=42`, thresholds chosen on validation then frozen, `anomaly_id = hash(dataset, unit_id, start, end, detectors)`. Rerun must diff to zero.
3. **Chronological split** 60/20/20 per dataset. Never tune on test. Report precision, recall, F1, MCC; never accuracy alone.
4. Unlabelled datasets: results come from **injected synthetic anomalies** (and OpenSSH rule pseudo-labels). Always mark them as such in code output and UI.
5. **Stream big files** in chunks (100k–500k lines). Time the first 500k lines, print the projection; if over 20 min, slice by time and log it in `profile.json`.
6. **Windows:** read the archive as a stream and stop at `max_lines` (default 2,000,000). Never extract the whole file.
7. **Single writer:** only the pipeline writes Parquet. Agents and UI open DuckDB read-only.
8. Mask IPs and hostnames before sending text to a hosted LLM. Keys in `.env` (gitignored). Every LLM call has a timeout and a rules fallback.
9. Windows 11 laptop, 16 GB RAM: use `pathlib`; no hard-coded `/` paths; keep raw data on D:.
10. AIT repo is GPL-3.0: re-implement ideas, never copy code.
11. Causal edges (Day 2) are "A precedes and predicts B". Never write "proves" or "causes" in UI text.
12. Real results go into PROJECT-CONTEXT §9 with how they were measured.

## Phases
Mark `[x]` as items finish. **Current phase: Day 2, Phase 5 (end-to-end demo) in progress: dashboard flow done; rehearsal and pitch left.**

### Phase 0 – Setup 
- [x] Repo skeleton as above; `requirements.txt` (pandas, pyarrow, duckdb, drain3, scikit-learn, lightgbm, shap, langgraph, langchain-core, streamlit, plotly, pydantic, python-dotenv); `.env.example`; `.gitignore`
- [x] `common/config.py` (paths from env var `LOGPULSE_DATA`, default `D:\bosch\data`), `common/schema.py`, `common/ids.py`
- [x] Download script `ingest/download.py`: Proxifier, HealthApp, OpenSSH, BGL, HDFS_v1, LogHub 2k samples; Windows streamed separately
- [x] `cli.py` skeleton with `profile`, `parse`, `detect`, `evaluate`, `analyse` commands
**Done when:** `python -m logpulse.cli parse --dataset proxifier --sample` parses the 2k sample and prints the template count.

### Phase 1 – Milestone 1: Setup & Exploration 
- [x] Adapters for all 6: header regex → ts, component, level, message (+ session_id for HDFS, label for HDFS/BGL)
- [x] Drain3 learn on the train period → freeze → match the rest; cache masked message → template_id
- [x] `events.parquet`, `templates.parquet` per dataset
- [x] `profile.json` per dataset: lines, time span, components, levels, template count, label ratio, unparsed rate, parse time
- [x] Chunking → `units.parquet`, `counts.parquet`; window size chosen so each split has enough units (print the counts)
- [x] Baseline metrics per unit: volume, error/warn rate, new templates
- [x] Parser accuracy (grouping + parsing accuracy) on the 2k samples
- [x] UI page: dataset picker, profile table, timeline (volume, error rate, top event types)
**Done when:** for every dataset we can show format, fields, components, time range, labels, event types and trends, with real numbers in §9.

### Phase 2 – Milestone 2: Anomaly Detection + Log Analysis Agent 
- [x] D1 new event type, D2 count-vector distance, D3 robust z-score spike (Must)
- [x] D5 IsolationForest + SHAP; counterfactual (Should); LightGBM on HDFS/BGL (Should); D4 n-gram (Could) — *D4 n-gram cut (first in the cut order)*
- [x] Vote → severity (≥2 detectors or an error spike = High)
- [x] Evidence: each anomaly → raw log lines (file + line numbers), top templates, unit vs baseline
- [x] Evaluator: P/R/F1/MCC on HDFS/BGL test split; injected-anomaly detection rate on the other 4
- [x] Agents in LangGraph: Orchestrator → Parser → Log Analysis → Critic (loop ≤2) → Code gate → findings; rules fallback; trace to `runs/*.jsonl`
- [x] UI: anomaly table, evidence drawer, SHAP bars, evaluation panel, agent trace
**Done when:** the Day 1 demo script (PROJECT-CONTEXT §11) runs live end to end.

## Day 2 starts here. Only begin when the team says "go to Day 2".
Before starting: re-read PROJECT-CONTEXT §0, §9 and §10 (what actually works and what was cut on Day 1) and fix any Day 1 Must item that is still broken first.

### Phase 3 – Milestone 3a: Correlation + Prediction agents (design v2, PROJECT-CONTEXT §4.1)
- [x] C1 Incidents (`xai/incidents.py`) + event timeline (`xai/timeline.py`)
- [x] C2 Stable causal edges (`xai/causal.py`): Granger + BH-FDR, 50 block bootstraps (keep ≥70%), PCMCI second opinion, test-split gain
- [x] C3 Hawkes excitation (`xai/hawkes.py`); C4 PageRank root cause (`xai/rootcause.py`)
- [x] A2 Knowledge graph (`xai/graph.py`): graph_nodes / graph_edges parquet per dataset
- [x] P1 Hazard model (`detect/predict.py`) + SHAP; P2 walk-forward + PSI drift; P3 conformal alarm levels (High 1% / Medium 5% FAR)
- [x] P4 Precursor signatures + CUSUM (`detect/precursors.py`) → unsupervised risk for the 4 unlabelled sets (marked)
- [x] E1 Episode-level early-warning scoring vs persistence + chance baselines (`eval/early_warning.py`)
- [x] **Correlation agent** + **Prediction agent** (rules path first); A1 Skeptic Critic refutation tools; everything through the code gate
- [x] Extra targets (team, 8 Dec): BGL major failures (≥3 steps) and HDFS block failure from its first N events (`detect/block_predict.py`)
- [x] UI: incidents, causal graph, risk + lead time + baselines, drift
**Done when:** BGL and HDFS each show an incident chain with root-cause ranking, a risk score with lead time and metrics beside baselines; the 4 unlabelled datasets show an unsupervised risk score (marked as such); rerun diff = 0.

### Phase 4 – Milestone 3b: Advisor agent + MCP 
- [x] `knowledge/runbooks/*.md`: one file per pattern we actually found (e.g. SSH brute force, BGL hardware/kernel errors, HDFS block failures), each with actions, expected impact, confidence notes
- [x] BM25 runbook search tool; withhold the answer when the evidence is weak
- [x] **Advisor agent** (Gemini ReAct + rules fallback, `agents/advisor.py`) (ReAct + RAG): answers "Why is X happening?", "What should I do?", "Which system is most at risk?" using read tools + runbooks; returns actions with confidence + expected impact + evidence IDs
- [x] *3b phase A (done 8 Dec): runbooks, own BM25 + trigger-event match with abstain, Advisor rules path (`agents/advisor.py`, `agents/runbooks.py`), Advisor tab with chat + approve/reject recorded in `runs/approvals.jsonl`. Phase B: interrupt + SQLite checkpointer, MCP server, counterfactual expected impact, LLM ReAct, advisor eval.*
- [x] LangGraph `interrupt`: actions are proposals and wait for human approval in the UI; nothing executes
- [x] MCP server (`mcp/server.py`) exposing the same tools (`profile`, `detect`, `get_evidence`, `explain`, `causal_graph`, `predict`, `search_runbooks`), each taking `dataset`; agents call the same `tools.py` functions in-process, MCP is for outside clients (dashboard MCP tab: live check + call log)
- [x] UI: chat panel to the Orchestrator; approve/reject buttons for actions
**Done when:** a typed question gets a grounded answer with clickable evidence IDs, and proposed actions wait for approval.

### Phase 5 – End-to-end demo + pitch 
- [x] One dashboard flow: overview (risk per dataset) → incident view (evidence, SHAP, counterfactual, causal chain, prediction, actions) → chat
- [ ] Rerun-diff = 0; "LLM off" fallback demo works; demo rehearsed twice on a clean run
- [ ] PROJECT-CONTEXT §9 filled with real numbers; §0 says what is live vs simulated
- [ ] 5-min pitch from PROJECT-CONTEXT §12; Docker only if everything else is done
**Done when:** "show the end-to-end working solution that correlates, predicts and recommends with clear evidence" can be answered live.

## LLM access
LangChain/LangGraph do not include an LLM. `agents/llm.py` is the only place that creates the model:
`init_chat_model(os.environ["LLM_MODEL"])`, e.g. `LLM_MODEL=anthropic:<model>` or `openai:<model>` or `google_genai:<model>` or `ollama:<model>`,
with the matching provider package installed and its key in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`).
Every call: timeout, retry once, then the rules fallback. Log the model name in each run manifest.
**Provider and key are PENDING; the team supplies them when we implement the agents.** Until then:
- never ask for, invent or hard-code a key; put placeholders in `.env.example` only (`LLM_MODEL=`, `ANTHROPIC_API_KEY=`, `OPENAI_API_KEY=`, `GOOGLE_API_KEY=`)
- `get_llm()` returns `None` when `LLM_MODEL` is unset, and every agent must still run on its rules path / default plan
- when the team gives the provider: install its package, fill `.env`, run one tool-calling smoke test, then continue

## Team split
Single project for now. Split into roles only when the team asks.
