# LogPulse Day 2 – who owns what, and how to explain it to the panel

One sentence for the panel: **"Agents decide, tools compute, code gates."** The LLM chooses and writes;
plain Python computes every number; a code gate rejects any number or ID that a tool did not produce.

Status today (8 Dec): everything below is built, measured and checked in the dashboard.
All numbers are on the **test split** (last 20% of time), with thresholds chosen on validation.
Rerun diff = 0 on all 6 datasets (same input → same output).

---

## The story in 5 steps (use this order in the demo)
1. **What happened?** Day 1 detectors flag unusual time windows (anomalies) with evidence lines.
2. **What belongs together?** Flags close in time with similar event types are grouped into **incidents**. *(Member 1, Member 3)*
3. **What led to what?** Event type A "precedes and predicts" B, tested statistically → **event chains** and **origin candidates**. *(Member 1, Member 3)*
4. **What happens next?** A risk score says how likely a failure is in the next 15/30/60 minutes, compared against simple baselines. *(Member 2)*
5. **What should I do?** The Advisor matches a runbook, proposes actions with confidence and measured impact. A human approves or rejects; nothing runs automatically. *(Member 3, Member 4)*

---

## Member 1 – Timeline & causal analysis
**Files:** `logpulse/xai/timeline.py`, `logpulse/xai/causal.py`, `logpulse/xai/incidents.py`, `logpulse/xai/hawkes.py`, `logpulse/xai/rootcause.py`

| Task in the brief | What we built | Status |
|---|---|---|
| Timeline for anomalies and top event types | `timeline.py` builds one regular **time grid** per dataset: per time step, the count of each top event type, total volume, and the anomaly flags. Output `grid.parquet`. | Done |
| Evidence IDs for events | Every incident, edge, origin candidate and prediction gets a stable `EV-…` ID (hash of where it comes from), in `evidence_d2.parquet`. | Done |
| Time-window event counts | The grid is exactly this: counts per event type per step (BGL 300 s, OpenSSH/HealthApp 600 s, Windows/HDFS 60 s, Proxifier 300 s). | Done |
| Granger tests, lags 1–3 | `causal.py`: "does the past of A (1–3 steps back) improve the prediction of B beyond B's own past and total log volume?" | Done |
| Multiple-testing correction | Bonferroni across the 3 lags, then **Benjamini–Hochberg FDR** (q = 0.05) across all 380 pairs. | Done |
| Causal edges + root-cause candidates | An edge is kept only if it is significant in ≥ 70% of **50 bootstrap re-samples** and strong enough (partial R² ≥ 0.02). Root-cause candidates = **personalized PageRank** walking backwards along the edges from the incident's event types. We call them **"origin candidates"** (we never claim cause). | Done |
| HDFS session → 5-minute windows | HDFS logs are per block (session), not per time. We put HDFS events on a **60-second grid** instead of 5 minutes: HDFS covers only 1.6 days, so 5 minutes gives too few steps for stable tests. | Done (60 s, not 5 min: say why) |

**Extras that make it stronger (say these):** PCMCI as a second opinion (a different causal-discovery method); an out-of-sample check on test; Hawkes model ("how much does one A event raise the rate of B shortly after").

**Explain it simply:** "We turn logs into a table: time step × event type counts. For each pair of event types we test whether one regularly comes before the other and helps predict it. We repeat this 50 times on re-sampled data and keep only edges that survive, so we don't report noise."

**Numbers to quote:** HDFS: 380 pairs tested → 86 stable edges, 67 also found by PCMCI, 52 confirmed on test. BGL: only 4 stable edges, because BGL changes over its 215 days. Example chain on HDFS: E11 "ask to replicate" → E7/E6, 120 s later; it survives all Skeptic tests.

**Panel will ask:** *"Is that causation?"* → "No. Granger means 'precedes and predicts'. That's why we say origin *candidates*, and the Skeptic agent actively tries to refute each edge."

---

## Member 2 – Prediction & risk
**Files:** `logpulse/detect/predict.py`, `logpulse/detect/episodes.py`, `logpulse/detect/precursors.py`, `logpulse/detect/block_predict.py`, `logpulse/eval/early_warning.py`

| Task in the brief | What we built | Status |
|---|---|---|
| LightGBM prediction for BGL and HDFS | A LightGBM **hazard model**: for each time step, the chance that a failure starts in each of the next steps, combined into "failure within the horizon". | Done |
| 15, 30, 60 minute horizons | All three are computed. | Done |
| Horizon chosen on validation | The horizon with the best validation "lift over chance" is recommended (BGL: 15 min). | Done |
| SHAP explanations | SHAP on each alarm: which features pushed the risk up (e.g. counts of E35 in the last hour). | Done |
| Lead time (first warning → labelled burst) | Per failure **episode**: was there an alarm before it, and how many minutes before (median lead). | Done |
| Anomaly-now baseline | "Persistence" baseline: alarm whenever Day 1 already shows a High flag. Also a **chance** baseline: random alarms at the same rate. | Done |
| Unsupervised risk for Windows/HealthApp/OpenSSH/Proxifier | Risk = percentile of **precursor signatures** (event types seen before bursts far more often than normal) + **CUSUM** (a running sum that rises when counts stay above normal). Always marked **UNSUPERVISED**. | Done |
| High/Medium/Low from validation thresholds | Conformal thresholds: High = only 1% of normal validation steps score above it, Medium = 5%. On test the false-alarm rate was 0.56% and 2.9%, so the promise holds. | Done |

**Extras:** walk-forward retraining over 4 test folds + PSI drift check; a "major failures only" target for BGL; **HDFS block prediction**: predicts whether a block will fail from its first 5 events.

**Explain it simply:** "For every moment we ask: will a failure start in the next 15 minutes? We compare our model with two baselines: 'Day 1 already flagged something' and 'random alarms'. Lift above 1 means better than chance."

**Numbers to quote (honest):**
- BGL, 15 min, 176 test episodes: hazard model early recall 0.114 at 8.1 false alarms/day, **lift 1.30** (better than chance); persistence lift 1.16. For major failures, persistence wins (lift 1.42). We report that openly.
- HDFS block prediction from the first 5 events: F1 0.219, precision 26.9× the base rate; **24% of failing blocks are flagged before their first warning line**, median 6.7 minutes early.
- HDFS time-based and the 4 unlabelled sets: fewer than 5 test episodes → we say "not enough to judge".

**Panel will ask:** *"Why is recall low?"* → "BGL drifts over 7 months and failures are rare. We show the baselines next to our model so you can judge the gain yourself; we don't hide that persistence is competitive."

---

## Member 3 – Correlation, Advisor & runbooks
**Files:** `logpulse/agents/correlation.py`, `logpulse/xai/graph.py`, `knowledge/runbooks/*.md`, `logpulse/agents/runbooks.py`, `logpulse/agents/advisor.py`

| Task in the brief | What we built | Status |
|---|---|---|
| Correlation agent: which anomalies are worth linking | Picks the top 5 incidents (linked ones first, then the largest) and builds their chains. | Done |
| Event chains: time order + shared components + lagged tests | Two incidents are linked if the second starts within 60 min of the first **and** a stable lagged edge connects their event types. Shared component is **reported**, not required (it would cut real cross-component chains, e.g. disk → network). | Done (component = reported) |
| Runbooks: SSH brute force, BGL hardware/kernel, HDFS block failures, HealthApp/Proxifier | 6 runbooks, written only from patterns we actually found: SSH brute force, BGL memory/parity errors, HDFS block replication/invalidation, Proxifier proxy failures, HealthApp recalculation bursts, Windows update bursts. | Done |
| BM25 search, no extra package | `runbooks.py`: about 40 lines of BM25 we wrote ourselves, **plus** a code check that the runbook's trigger event types really appear in the incident. If either is weak → **the answer is withheld**. | Done |
| Advisor for diagnosis + recommendations | Answers "Why is this happening?", "What should I do?", "Which system is most at risk?". With Gemini: the LLM chooses tools and writes the answer. Without it: rules path. | Done |
| Evidence IDs, confidence, expected impact | Every answer cites `EV-…` / `I-…` IDs. **Confidence is computed by code** (trigger overlap, text match, real labels, Skeptic result). **Expected impact is measured**: how many of the incident's anomalies would look normal if the runbook's trigger events were removed (Day 1 counterfactual). | Done |

**Explain it simply:** "The Advisor is like a junior engineer who must show their working. It can only quote numbers from our tools. If it invents one, the code gate rejects the answer and we show the rules answer instead. If no runbook fits, it says so instead of guessing."

**Numbers to quote:** BGL → memory-error runbook, confidence High. HDFS → block-invalidation runbook, confidence Medium, lowered because one chain link was refuted by the Skeptic. Windows → **withheld** (no trigger event matched): a good example of honest abstention. Proxifier: 3 of 5 anomalies would look normal if the runbook's trigger events were removed.

**Panel will ask:** *"What stops the LLM from hallucinating?"* → "Three things: it only sees tool outputs; the validator checks every number and ID against those outputs; actions and confidence are computed by code, not written by the LLM."

---

## Member 4 – MCP, UI & integration
**Files:** `logpulse/ui/app.py`, `logpulse/ui/day2.py`, `logpulse/ui/advisor_ui.py`, `logpulse/mcp/server.py`

| Task in the brief | What we built | Status |
|---|---|---|
| Local MCP server with all 7 tools | `logpulse/mcp/server.py`: `profile`, `detect`, `get_evidence`, `explain`, `causal_graph`, `predict`, `search_runbooks` over stdio. Checked by `python -m logpulse.mcp.client_check bgl` (starts the server as a real MCP client would and calls all 7). | Done |
| Each tool takes `dataset` | Yes, all 7 (checked by the client test). MCP wraps `agents/tools.py`, so agents and MCP share one implementation. `detect` is read-only. | Done |
| Causal graph tab (Plotly network) | "Causal graph" tab: event types as nodes coloured by component, Granger + Hawkes edges, refuted edges in red, an "Ask the Skeptic" button that runs the refutation tests live. | Done |
| Risk tabs per dataset | "Risk & prediction" tab: risk over time, alarms, episodes, SHAP for an alarm, drift, precursors; UNSUPERVISED marked. | Done |
| Lead time beside prediction metrics | The early-warning table shows early recall, median lead, false alarms/day and lift vs chance per method, side by side. | Done |
| Chat panel connected to the Orchestrator | "Advisor" tab with chat → the **Advisor graph** (LangGraph): advise → approve → record. The Orchestrator graph (Day 1+2 agents) produces the findings the Advisor reads. | Done |
| Approve / Reject buttons | Approve / reject / decide later per action, then "Submit decisions"; written to `runs/approvals.jsonl` as "approved, not executed". | Done |
| LangGraph interrupt for approval | `agents/approval.py`: the graph **pauses** at `interrupt()` and its state is saved in SQLite (`runs/advisor_checkpoints.sqlite`), so it survives page reloads. Submitting resumes it with `Command(resume=…)`. | Done |
| Actions never executed automatically | There is no execution code at all; approval only records a decision. | Done |

**Explain it simply:** "The dashboard is read-only: it can show and record decisions but cannot change systems. MCP makes the same tools usable by any AI client (e.g. Claude Desktop), so our analysis isn't locked into our UI."

---

## What is live vs simulated (say this before the panel asks)
- **Labelled (real):** HDFS and BGL. **Unlabelled:** Windows, HealthApp, OpenSSH, Proxifier. Their results are marked UNSUPERVISED / SYNTHETIC everywhere.
- **LLM:** Gemini (`gemini-3.5-flash-lite`) is connected. The Advisor gives the LLM at most 45 s in total (`ADVISOR_LLM_BUDGET_S`). On any error, timeout or quota limit (the free key hit its quota today), every agent falls back to its rules path, so the demo never breaks.
- IPs and hostnames are masked before text goes to Gemini. The key is only in `.env`.

## How to run
```
.venv\Scripts\python -m logpulse.cli correlate --dataset bgl      # Day 2 tools for one dataset
.venv\Scripts\python -m logpulse.cli analyse --dataset bgl        # all agents
.venv\Scripts\python -m logpulse.agents.advisor bgl               # Advisor: the 3 questions
.venv\Scripts\python -m logpulse.agents.llm_smoke                 # check Gemini + tool calling
.venv\Scripts\python -m logpulse.mcp.client_check bgl            # MCP: start server, call all 7 tools
.venv\Scripts\python -m logpulse.agents.approval                  # interrupt: pause, resume, record
.venv\Scripts\streamlit run logpulse/ui/app.py                    # dashboard, 127.0.0.1:8501
```
