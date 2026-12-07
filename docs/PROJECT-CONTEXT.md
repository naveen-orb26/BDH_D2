# PROJECT CONTEXT: LogPulse – Predictive Incident Intelligence
Bosch BGSW AI Hackathon, VIT Chennai (Mon 7 – Tue 8 Dec 2026).
Repo: https://github.com/nischay1277/bosch-hackathon-18 (local `D:\bosch\logpulse`, branch `main`).

**What this file is:** the single source of truth for the project. Give it to any LLM to continue the work or build the pitch.
**Rule for any LLM reading this:** use only facts written here. Numbers come **only** from §9. If a value is missing, write "TBD". Never invent results.
**Update §0, §9 and §10** whenever a phase finishes.

---

## 0. Live status
| Field | Value |
|---|---|
| Architecture | **LOCKED v1.0, 14:25 Mon.** Change only by a new entry in §10 |
| Current phase | **Day 1 done (Phases 0–2).** Waiting for "go to Day 2" |
| Works end-to-end (verified live) | All 6 datasets: raw archive → adapter → Drain3 (learn/freeze/match) → events/templates Parquet → profile → units + counts → D1/D2/D3/D5 (+ LightGBM on HDFS/BGL) → vote/severity → evidence (raw line numbers, top event types, unit vs baseline) + SHAP + counterfactual → evaluator → LangGraph agents (Orchestrator → Parser → Log Analysis → Critic → code gate) → findings.json + trace → Streamlit dashboard. Rerun diff = 0 on all datasets. |
| Simulated / mocked (say so in the demo) | **No LLM yet: all agents run their rules path** (`generated_by = rules`). Results on Windows, HealthApp, OpenSSH, Proxifier are **SYNTHETIC injections** (+ OpenSSH **PSEUDO-labels**). Windows = first 2M lines only. SQLite checkpointer not installed: in-memory checkpointer. |
| LLM provider + API key | **PENDING – the team supplies it when the agents are implemented.** Code path is ready (`agents/llm.py`); needs `langchain` + the provider package |
| Open decisions | LLM provider; whether to install `langgraph-checkpoint-sqlite`; push to GitHub |

**How to run** (from `E:\BGSW`):
```
.venv\Scripts\python -m logpulse.cli download --dataset all        # extract archives (Windows streamed, 2M lines) + 2k samples
.venv\Scripts\python -m logpulse.cli all --dataset openssh          # parse -> profile -> chunk -> detect -> evaluate -> analyse
.venv\Scripts\python -m logpulse.cli parser-accuracy --dataset all
.venv\Scripts\python -m logpulse.eval.rerun_diff --dataset all      # after a second `detect`: must print "identical"
.venv\Scripts\python -m logpulse.eval.report                        # the §9 table
.venv\Scripts\python -m tests.test_agents                           # Critic + gate reject an invented number
.venv\Scripts\streamlit run logpulse/ui/app.py                      # dashboard on 127.0.0.1:8501
```

## 1. One-line pitch
LogPulse learns what "normal" looks like in each system's logs, flags what is different with the exact log lines as proof, and (Day 2) predicts and explains incidents before they happen. ML does the detecting, LLM agents do the reasoning, and code checks every number.

## 2. Problem statement (from the Bosch slides)
> Build an AI agent or a system of collaborating agents that analyses historical application and infrastructure log data to identify abnormal behaviour, detect emerging issues and predict potential system failures before they occur.

Solution flow on the slide: Understand logs → Detect anomalies → Correlate events → Predict failures → Recommend actions.

**Day 1 – "Build the System's Eyes"**
1. Ingest & explore: load data; explore formats; understand sources, services, time range.
2. Parse & structure: clean, normalise; extract timestamp, service, level, message; queryable format.
3. Key events & metrics: errors, warnings, restarts, timeouts; baseline volume and error rate; trends.
4. Detect early anomalies: threshold / statistical / ML; error spikes; early-warning signals **with evidence (log lines, metrics, time window)**.
5. Summarise insights to feed Day 2.
- **Milestone 1 (Setup & Exploration):** dataset loaded and explored; format and structure understood; key services, events, metrics identified.
- **Milestone 2 (Anomaly Detection):** build the **Log Analysis Agent**; detect unusual patterns and error spikes; early-warning signals with evidence.
- **Day 1 checkpoint:** *"Show us how you explored the logs, what key patterns you found, and what early signals indicate risk."*

**Day 2 – "Build the System's Brain & Advisor"**
Correlate & enrich events, build a timeline → predict incidents, score High/Medium/Low → actionable recommendations with confidence and impact → **Advisor Agent** answering natural-language questions with evidence → end-to-end demo with dashboard.
- **Milestone 3:** Correlation and Prediction agents; explainable recommendations.
- **Day 2 checkpoint:** *"Show the end-to-end working solution that correlates, predicts and recommends with clear evidence."*

**Deliverables:** working prototype; **multi-agent (at least 3–5 agents)**; dashboard; predictions with explanation; ≤5-min presentation.
**Stretch:** root cause with an evidence graph; time-to-failure; NL queries; LangGraph/CrewAI.
**Judging criteria:** not on the slides → **ask the mentors.**

## 3. How it works, in plain words (know this by heart)
1. **Split each line** into header (time, component, level) and message. One small *adapter* per system knows its layout.
2. **Templates:** Drain3 turns millions of messages into a few hundred *event types* by replacing the changing parts with `<*>`.
   `Failed password for invalid user admin from 1.2.3.4 port 22` → `E5: Failed password for invalid user <*> from <*> port <*>`
3. **Chunk** the lines: by **session** (HDFS block ID) or by **time window** (e.g. 5 minutes) for the others.
4. **Count table:** one row per chunk, one column per event type, plus totals and error counts. *Everything after this uses this table, and it looks the same for all 6 systems.*
5. **Learn normal** from the earliest 60% of the timeline, separately per system.
6. **Flag what's different:** new event type, spike, unusual mix (IsolationForest). None of these need labels, so they work on all 6 systems.
7. **Prove it:** on HDFS and BGL, compare with the labels (precision, recall, F1). Also train a supervised model there (LightGBM). On the 4 unlabelled systems, insert fake anomalies and check we catch them, and say so.
8. **Explain each flag:** which event types drove it (SHAP), the raw log lines, and what would make it normal (counterfactual).
9. **Agents (LangGraph + LLM)** sit on top: they decide what to run, investigate the top flags, write findings, and a Critic checks every claim. The LLM never produces a number.

## 4. Architecture
**Two axes**
- **Agents are horizontal:** the same agents handle every dataset. Each does one step of the job.
- **Models are vertical:** each dataset has its own *system bundle*: adapter, frozen Drain3 templates, baseline, thresholds and trained models in `artifacts/<dataset>/`. Every tool takes `dataset=` and loads only that bundle. Datasets are never pooled.

**Principle: agents decide, tools compute, code gates.**

```
User / Streamlit dashboard
   |
[Orchestrator agent] plan -> code checks plan order -> run; replan on failure (max 2); default plan if LLM is down
   |
[Parser agent]        ReAct: sample lines -> propose layout -> test (>=99% parse or retry, max 3) -> Drain3 -> name templates
   |                  -> Parquet + DuckDB
[Log Analysis agent]  ReAct: read profile -> choose grouping, window, detectors (from a registry)
   |                  -> run detector tools -> investigate top-K -> draft findings with evidence IDs
[Critic agent]        checks each claim against evidence -> "revise" (max 2 rounds) or "approved"
   |
[Code gate]           every number and ID exists? -> pass: findings + dashboard + trace | fail: rules-only summary
--- Day 2 ---
[Correlation agent] -> [Prediction agent] -> [Advisor agent] (RAG over runbooks, actions need human approval)
All Day 2 output also goes through the Critic and the code gate.
```

**Agents**
| Agent | Day | Pattern | What the LLM decides | Tools (code) | Limits |
|---|---|---|---|---|---|
| Orchestrator | 1 | Plan-and-execute supervisor | Step plan for the goal | agent registry, run manifest | plan must pass dependency check; max 2 replans |
| Parser | 1 | ReAct | Header layout of a new format; template names + categories | `sample_lines`, `test_layout`, `run_drain`, `save_template_names` | ≥99% parse rate; max 3 tries; names checked by code |
| Log Analysis | 1 | ReAct + tools | Grouping, window size, which detectors; which anomalies to investigate | `profile`, `run_detector`, `score_on_validation`, `get_anomalies`, `get_raw_lines`, `compare_to_baseline`, `explain_shap`, `counterfactual` | configs only from registry; top-K ≤ 20; max 8 tool calls per anomaly |
| Critic | 1 | Reflection | Is each claim supported, overstated, or missing evidence? | `get_evidence`, `recompute_stat` | max 2 rounds; code gate is final |
| Correlation | 2 | ReAct | Which event chains matter | timeline, co-occurrence, Granger / PCMCI (within one dataset) | shown as "precedes and predicts", never "proves" |
| Prediction | 2 | Tool use | Horizon; explains the risk | next-window model (LightGBM + SHAP), lead time | metrics shown beside every prediction |
| Advisor | 2 | ReAct + RAG | Answers questions; ranks actions | all read tools, BM25 runbook search | actions are proposals; LangGraph `interrupt` for approval |

**Stack**
| Concern | Choice |
|---|---|
| Language | Python 3.11, Windows 11 |
| Parsing | Drain3 + one adapter per dataset |
| Data store | **Parquet files + DuckDB** (analytics on millions of rows) |
| Agent state | **SQLite**: LangGraph checkpointer, memory, feedback; trace also as JSONL |
| ML | scikit-learn (IsolationForest), LightGBM, SHAP; statsmodels / tigramite on Day 2 |
| Agents | LangGraph (graph, ReAct agents, checkpointer, interrupt) + `langchain-core` for LLM and tool wiring |
| Tool protocol | Plain Python tools on Day 1; the same tools as an **MCP server** on Day 2 |
| LLM | Hosted model with tool calling via a LangChain provider package (**TBD**); Ollama only as a fallback |
| UI | Streamlit + Plotly, bound to 127.0.0.1 |

**LLM access:** LangChain is a library, not an LLM. It talks to a provider through a package (`langchain-anthropic`, `langchain-openai`, `langchain-google-genai`, `langchain-ollama`…), and the provider needs its own API key in `.env`. All code gets the model from one place, `agents/llm.py`, via `init_chat_model("<provider>:<model>")`, so switching provider is a one-line change in `.env` (`LLM_MODEL=…`). Fallback: local Ollama; if no LLM is reachable, the rules-only path runs.
**Until the key is supplied:** `LLM_MODEL` is unset, `get_llm()` returns `None`, the Orchestrator uses its default plan, and the Parser, Log Analysis and Critic agents use their rules path. Phases 0–1 never need the LLM, so nothing is blocked.

**Single-writer rule:** only the pipeline writes Parquet. Agents and the dashboard open DuckDB **read-only**.

## 5. Datasets (all 6 LogHub system types)
| System type | Dataset | Lines | Raw size | Labels | Chunk by | Mode |
|---|---|---|---|---|---|---|
| Distributed | HDFS_v1 | 11,175,629 | 1.47 GiB | per block (`anomaly_label.csv`) | session (block ID `blk_…`) | unsupervised + supervised |
| Supercomputer | BGL | 4,747,963 | 708.76 MiB | per line (first field `-` = normal) | time window | unsupervised + supervised |
| Operating system | Windows (first ~2M lines only) | 114,608,388 total | 26.09 GiB total | none | time window | unsupervised |
| Mobile | HealthApp | 253,395 | 22.44 MiB | none | time window | unsupervised |
| Server | OpenSSH | 655,146 | 70.02 MiB | none | time window | unsupervised (+ rule pseudo-labels) |
| Standalone | Proxifier | 21,329 | 2.42 MiB | none | time window | unsupervised |

- Source: LogHub (github.com/logpai/loghub); download links on its README. The AIT `anomaly-detection-log-datasets` repo was also given by Bosch (GPL-3.0: reuse ideas, never copy code).
- **Windows:** stream the archive and stop after ~2M lines; never unpack all 26 GiB. Fallback for the OS type: Linux (25,567 lines).
- Parsing quirks to handle: OpenSSH and Proxifier timestamps have **no year** (assume one, say so); HealthApp uses `YYYYMMDD-HH:MM:SS:ms|component|pid|message`.
- LogHub 2k-line samples ship with true templates. They are used **only** to measure the parser.

## 6. Evaluation protocol (keeps results honest)
- **Chronological split per dataset:** train 60% (learn normal) / validation 20% (pick thresholds) / test 20% (report). Never tune on test. Print the anomaly ratio in each part.
- **Labelled (HDFS, BGL):** precision, recall, F1, MCC, false alarms per day, PR-AUC for scored detectors. Never accuracy alone. Compare unsupervised detectors vs supervised LightGBM.
- **Unlabelled (4 sets):** inject synthetic anomalies into the test split (error burst, unseen event type, volume spike) and report detection rate. OpenSSH also gets rule pseudo-labels (failed-login bursts). **Always labelled as synthetic or pseudo, never as real accuracy.**
- **Parser:** grouping accuracy and parsing accuracy on the 2k samples; template-growth curve.
- **Explanations:** faithfulness (removing the top SHAP event types must drop the score); share of narrative sentences the Critic/gate can tie to evidence.
- **Repeatability:** fixed Drain3 config, `random_state=42`, frozen thresholds, anomaly_id = hash(dataset, unit_id, start, end, detectors); a rerun must diff to zero.
- **Data problems are reported, not hidden:** unparsed-line rate, out-of-order timestamps, duplicates, label conflicts.

## 7. Responsible AI & security
- LLM is used for planning, layout inference, template naming (once per template), investigation, critique and explanations. **Parsing, metrics, detection, scoring and evaluation are deterministic code.**
- Hallucination control: LLM sees only a facts JSON; outputs need evidence IDs; validator rejects unknown numbers/IDs; rules-only fallback.
- Bounded autonomy: tool allowlists, step limits, timeouts, Pydantic-typed outputs; plan checked against a dependency graph.
- Human approval for every Day 2 action (restart, scale, block IP); nothing executes.
- Secrets in `.env` (gitignored); raw data stays out of git; **mask IPs and hostnames before text goes to a hosted LLM**; UI on 127.0.0.1.
- Limits to say out loud: no CPU/memory/latency columns in these logs (resource signals come from event categories); datasets are from different systems and years, so correlation is only *within* a dataset; Windows is a slice; 4 systems have no real labels.

## 8. Plan
Work is done **phase by phase**, in the order below. A phase starts only when the team asks for it. The full checklists are in `CLAUDE.md`.
| Phase | Day | What | Done when |
|---|---|---|---|
| 0 Setup | 1 | Repo skeleton, schema, downloads, CLI | Proxifier 2k sample parses |
| 1 Milestone 1 | 1 | Adapters, Drain3, Parquet, profiles, count tables, timeline UI | All 6 datasets profiled with real numbers |
| 2 Milestone 2 | 1 | Detectors, evidence, evaluator, SHAP, Log Analysis + Critic agents, UI | Day 1 demo (§11) runs live |
| 3 Milestone 3a | 2 | Correlation + Prediction agents, causal tool, risk + lead time | Event chains + risk scores with metrics |
| 4 Milestone 3b | 2 | Advisor agent, runbooks, human approval, MCP server | Grounded Q&A; actions wait for approval |
| 5 Final | 2 | End-to-end dashboard, rehearsal, pitch | Day 2 checkpoint answered live |

**Processing order:** OpenSSH (small, builds the pipeline) → BGL (labels) → HealthApp, Proxifier → HDFS_v1 → Windows slice.
**Budget:** ≤30 min from raw file to flags per dataset. Time the first 500k lines; if the projection is over 20 min, use a time slice and say so.
**Cut order if late:** D4 n-gram → LLM template naming → LightGBM → D5 + SHAP. Never cut D1–D3, evidence IDs or the evaluator.
**Team split:** one project for now; split into roles when asked.

## 9. Measured results (ONLY real numbers)
Generated by `python -m logpulse.eval.report` on 7 Dec (Day 1). All detector numbers are on the **test split** (last 20% of lines by time); thresholds were chosen on validation and frozen. Labelled = real labels; SYNTHETIC/PSEUDO are marked.

| Dataset | Metric | Value | How measured |
|---|---|---|---|
| hdfs | Lines parsed / unparsed rate | 11,175,629 / 0.0000% | profile.json; parse time 258.6 s |
| hdfs | Time span; event types (new after freeze) | 1.61 days; 46 (2) | Drain3 learns on train period, frozen, matches the rest |
| hdfs | Parser GA / PA (2k sample) | 0.998 / 0.831 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| hdfs | Units (train/val/test) | 575,061 sessions (333401/121113/120547) | chronological 60/20/20 by line time |
| hdfs | D1 test P/R/F1/MCC | 1.000 / 0.001 / 0.002 / 0.032 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC -; false alarms/day 0.0 |
| hdfs | D2 test P/R/F1/MCC | 0.803 / 1.000 / 0.890 / 0.894 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC 0.7678; false alarms/day 3154.98 |
| hdfs | D3 test P/R/F1/MCC | 0.977 / 0.105 / 0.189 / 0.318 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC 0.5384; false alarms/day 32.33 |
| hdfs | D5 test P/R/F1/MCC | 0.720 / 0.657 / 0.687 / 0.683 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC 0.6754; false alarms/day 3271.36 |
| hdfs | SUP test P/R/F1/MCC | 1.000 / 0.984 / 0.992 / 0.992 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC 0.9997; false alarms/day 0.0 |
| hdfs | vote_any_unsupervised test P/R/F1/MCC | 0.796 / 1.000 / 0.886 / 0.890 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC -; false alarms/day 3290.75 |
| hdfs | vote_2plus_unsupervised test P/R/F1/MCC | 0.728 / 0.658 / 0.691 / 0.687 | REAL labels, test split (120,547 units, 1,984 anomalous); PR-AUC -; false alarms/day 3154.98 |
| hdfs | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 1.00 | SYNTHETIC, 50 test units per kind; clean units flagged 0.000; burst by size: 3x_p95 (20 lines) 1.00, 10x_p95 (40 lines) 1.00, 30x_p95 (120 lines) 1.00 |
| hdfs | Agents (no LLM) | 10 findings + 0 signals; critic approved; gate passed True | generated_by=rules |
| bgl | Lines parsed / unparsed rate | 4,747,963 / 0.0000% | profile.json; parse time 84.8 s |
| bgl | Time span; event types (new after freeze) | 214.68 days; 412 (188) | Drain3 learns on train period, frozen, matches the rest |
| bgl | Parser GA / PA (2k sample) | 0.969 / 0.902 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| bgl | Units (train/val/test) | 14,494 300 s windows (4063/6759/3672) | chronological 60/20/20 by line time |
| bgl | D1 test P/R/F1/MCC | 0.103 / 0.833 / 0.184 / 0.162 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC -; false alarms/day 28.15 |
| bgl | D2 test P/R/F1/MCC | 0.154 / 0.892 / 0.263 / 0.281 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC 0.3424; false alarms/day 19.0 |
| bgl | D3 test P/R/F1/MCC | 0.194 / 0.742 / 0.308 / 0.300 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC 0.2269; false alarms/day 11.98 |
| bgl | D5 test P/R/F1/MCC | 0.988 / 0.338 / 0.503 / 0.564 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC 0.4605; false alarms/day 0.02 |
| bgl | SUP test P/R/F1/MCC | 0.088 / 0.646 / 0.155 / 0.088 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC 0.4036; false alarms/day 25.98 |
| bgl | vote_any_unsupervised test P/R/F1/MCC | 0.099 / 0.963 / 0.179 / 0.179 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC -; false alarms/day 34.17 |
| bgl | vote_2plus_unsupervised test P/R/F1/MCC | 0.163 / 0.892 / 0.275 / 0.294 | REAL labels, test split (3,672 units, 240 anomalous); PR-AUC -; false alarms/day 17.88 |
| bgl | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 0.74 | SYNTHETIC, 50 test units per kind; clean units flagged 0.720; burst by size: 3x_p95 (1249 lines) 1.00, 10x_p95 (4163 lines) 1.00, 30x_p95 (12491 lines) 1.00 |
| bgl | Early flag before burst / chance rate | 0.649 / 0.735 (median lead 37.5 min) | labelled: a flag on a NORMAL test window within 60 min before a labelled anomalous burst |
| bgl | Agents (no LLM) | 10 findings + 5 signals; critic approved; gate passed True | generated_by=rules |
| windows | Lines parsed / unparsed rate | 1,996,275 / 0.1863% | profile.json; parse time 71.8 s |
| windows | Time span; event types (new after freeze) | 27.42 days; 1061 (56) | Drain3 learns on train period, frozen, matches the rest |
| windows | Parser GA / PA (2k sample) | 0.993 / 0.994 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| windows | Units (train/val/test) | 822 5 s windows (508/61/253) | chronological 60/20/20 by line time |
| windows | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 0.06 / 1.00 / 0.16 | SYNTHETIC, 50 test units per kind; clean units flagged 0.060; burst by size: 3x_p95 (214 lines) 0.06, 10x_p95 (716 lines) 1.00, 30x_p95 (2149 lines) 1.00 |
| windows | Early flag before burst / chance rate | 0.889 / 0.289 (median lead 3.85 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| windows | Agents (no LLM) | 10 findings + 5 signals; critic approved; gate passed True | generated_by=rules |
| healthapp | Lines parsed / unparsed rate | 253,394 / 0.0004% | profile.json; parse time 4.7 s |
| healthapp | Time span; event types (new after freeze) | 10.49 days; 194 (26) | Drain3 learns on train period, frozen, matches the rest |
| healthapp | Parser GA / PA (2k sample) | 0.900 / 0.898 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| healthapp | Units (train/val/test) | 1,226 600 s windows (755/259/212) | chronological 60/20/20 by line time |
| healthapp | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 0.06 / 1.00 / 0.24 | SYNTHETIC, 50 test units per kind; clean units flagged 0.040; burst by size: 3x_p95 (20 lines) 0.06, 10x_p95 (30 lines) 0.16, 30x_p95 (90 lines) 1.00 |
| healthapp | Early flag before burst / chance rate | 0.062 / 0.13 (median lead 20.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| healthapp | Agents (no LLM) | 10 findings + 1 signals; critic approved; gate passed True | generated_by=rules |
| openssh | Lines parsed / unparsed rate | 655,147 / 0.0000% | profile.json; parse time 12.4 s |
| openssh | Time span; event types (new after freeze) | 28.43 days; 49 (3) | Drain3 learns on train period, frozen, matches the rest |
| openssh | Parser GA / PA (2k sample) | 0.787 / 0.785 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| openssh | Units (train/val/test) | 2,705 600 s windows (2037/205/463) | chronological 60/20/20 by line time |
| openssh | Vote-any vs PSEUDO-labels P/R/F1 | 0.412 / 0.350 / 0.378 | PSEUDO: failed-login lines (E2,E3,E5,E6,E9,E10,E11,E12,E18,E34,E35,E36,E41) per window >= max(train p95, 20) = 570 |
| openssh | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 0.38 | SYNTHETIC, 50 test units per kind; clean units flagged 0.040; burst by size: 3x_p95 (1716 lines) 1.00, 10x_p95 (5720 lines) 1.00, 30x_p95 (17160 lines) 1.00 |
| openssh | Early flag before burst / chance rate | 0.222 / 0.06 (median lead 15.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| openssh | Agents (no LLM) | 10 findings + 2 signals; critic approved; gate passed True | generated_by=rules |
| proxifier | Lines parsed / unparsed rate | 21,329 / 0.0000% | profile.json; parse time 0.5 s |
| proxifier | Time span; event types (new after freeze) | 96.33 days; 12 (0) | Drain3 learns on train period, frozen, matches the rest |
| proxifier | Parser GA / PA (2k sample) | 1.000 / 0.516 | LogHub 2k ground truth; Drain3 learns on all 2k lines |
| proxifier | Units (train/val/test) | 3,346 5 s windows (2594/504/248) | chronological 60/20/20 by line time |
| proxifier | SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5) | 1.00 / 1.00 / 0.30 | SYNTHETIC, 50 test units per kind; clean units flagged 0.080; burst by size: 3x_p95 (20 lines) 1.00, 10x_p95 (20 lines) 1.00, 30x_p95 (30 lines) 1.00 |
| proxifier | Early flag before burst / chance rate | 0.667 / 0.494 (median lead 3.0 min) | unlabelled: a Medium/Low flag within 60 min before a burst of High flags (no labels) |
| proxifier | Agents (no LLM) | 10 findings + 5 signals; critic approved; gate passed True | generated_by=rules |

**What the numbers say (for the pitch, honestly):**
- HDFS: unsupervised D2 (event-mix distance) F1 0.890; supervised LightGBM F1 0.992 (HDFS is known to be easy for supervised models).
- BGL: hardest set. D5 IsolationForest is the most precise (P 0.988, R 0.338); the other detectors are recall-heavy with many false alarms. LightGBM trained on the first 60% does **not** transfer to the last 20% (F1 0.155): BGL drifts over its 215 days.
- BGL early warning: flags precede 64.9% of labelled bursts, but a random window has an earlier flag 73.5% of the time → **no early-warning value above chance at window level** (the Day 2 Prediction agent should address this).
- HealthApp/Windows: small error bursts (3× train p95) are mostly missed (0.06); bursts of 30× (HealthApp) / 10× (Windows) are always caught: thresholds frozen at the val 99th percentile are conservative.
- Parser: Proxifier `sim_th` was picked on the same 2k sample it is scored on (GA 1.000 is optimistic). Proxifier PA 0.516 is low because LogHub writes `bytes<*>sent` while we drop the bracketed size.
- Windows slice: CBS logs come in bursts; even with 5 s windows the val split has only 61 units.

## 10. Decisions log (newest first)
- 7 Dec Day 1 (end) – Day 1 implementation decisions (no architecture change):
  - Location: code + data in `E:\BGSW` (team choice), `LOGPULSE_DATA=E:\BGSW\data`; archives read in place; local git repo. Old notebooks/outputs kept as reference only.
  - Drain3 frozen matching uses Drain's own tree search at the learning `sim_th` (drain3 `match()` needs an exact match and marked 214 BGL types "new"). Unmatched messages get `N…` IDs from a second miner → D1.
  - Masking (ours, before Drain): block IDs, host:port, IPs, hex, numbers; adapter-specific extra masks (Proxifier sizes/lifetime).
  - Error line = native level ERROR/FATAL/SEVERE/FAILURE/CRITICAL **or** template category "error" (keyword rules). Datasets without levels (HealthApp, OpenSSH, Proxifier) rely on categories only.
  - Window size: largest of 3600…5 s with ≥200 non-empty units in every split; labelled sets also need anomaly ratio ≤10% per split (BGL → 300 s). HDFS = sessions (block IDs; a line with several blocks counts for each).
  - Thresholds frozen on val: labelled → best val F1; unlabelled → val 99th percentile; D3 never below robust z 3.5; D1 any new line (unlabelled).
  - Severity: High = ≥2 detectors or error spike; Medium = 1 detector at ≥1.5× threshold; Low = rest. Score = max(score/threshold), capped at 10.
  - SHAP + counterfactual precomputed for top 100 anomalies overall + top 100 in test. D4 n-gram cut (first in the cut order).
  - Synthetic injection is done on the count table (not raw lines); error bursts also reported at 10× and 30× train p95. OpenSSH pseudo-label: failed-login lines per window ≥ max(train p95, 20).
  - Early signals always printed next to a chance rate.
  - Agents: Log Analysis investigates the test split first (K=10, ≤8 tool calls each). Critic: validator + overclaim words + severity match + recomputed n_lines. Gate falls back to the rules summary on any failure (tested).
  - Assumed years: OpenSSH 2017, Proxifier 2016 (+1 on Dec→Jan). HealthApp 2018 dates are unpadded (`201811` = 2018-01-01).
- 14:25 Mon – Architecture LOCKED v1.0. LLM provider + key pending (supplied by the team at implementation). No fixed milestone times; phases run when the team asks. Single project; team split on request.
- 14:15 Mon – Final architecture: multi-agent only (not multimodal). Agents by job (Bosch names); one system bundle per dataset. All 6 system types: HDFS_v1, BGL (labelled), Windows slice, HealthApp, OpenSSH, Proxifier (unlabelled). Parquet + DuckDB for data, SQLite for agent state. LangGraph + langchain-core; MCP on Day 2. SHAP + counterfactual on Day 1; Granger/PCMCI on Day 2. Supervised LightGBM on the labelled sets.
- 13:25 Mon – Agentic design: LLM orchestrator with plan check; Parser, Log Analysis, Critic agents; code gate; rules fallback; agent trace + replayable run manifest.
- 13:00 Mon – Drain3 learn → freeze → match with a message cache; LLM-per-line classification rejected (slow, non-deterministic, no notion of normal).
- 12:40 Mon – Bosch gave LogHub + AIT repo as data sources.

## 11. Day 1 demo script (≤90 s)
1. Dataset picker → profile: lines, time span, components, levels, event types, parser accuracy.
2. Timeline: volume, error rate, top event types per window; anomaly markers.
3. Click the top anomaly → detectors fired, score, SHAP bars, counterfactual; evidence drawer with raw lines.
4. Early signals: flags before a labelled failure burst on BGL, with lead time.
5. Findings from the Log Analysis agent, approved by the Critic; click an evidence ID → raw lines. Toggle "no LLM" → same facts from rules.
6. Evaluation panel: P/R/F1 on HDFS/BGL; injected-anomaly detection rate on the other 4 (marked synthetic).

## 12. Presentation brief
Prompt to paste with this file:
> Using ONLY the facts in this file, create a 10–12 slide deck for a ≤5-minute pitch to Bosch engineers. One idea per slide, ≤5 bullets, ≤10 words per bullet, 2–3 sentences of speaker notes each. Numbers only from §9; show "TBD" otherwise. Turn the §4 diagram into the architecture slide. Engineering tone, no hype.

Slides: title + pitch (§1) · problem (§2) · how it works (§3) · architecture (§4) · datasets (§5) · AI vs code (§7) · demo (§11) · results (§9) · honest limits (§7) · plan (§8).
