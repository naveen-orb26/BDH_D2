"""LogPulse dashboard (Day 1 + Day 2 Milestone 3a tabs in ui/day2.py). Read-only: Parquet through DuckDB, JSON outputs, agent traces.

    .venv\\Scripts\\streamlit run logpulse/ui/app.py --server.address 127.0.0.1
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARE_MODE = os.environ.get("LOGPULSE_SHARE") == "1"     # set by share.ps1: read-only view for a public link
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from logpulse.agents import tools  # noqa: E402
from logpulse.common.config import DATASETS, LABELLED, RUNS_DIR, artifacts, processed  # noqa: E402
from logpulse.ingest.store import query  # noqa: E402
from logpulse.ui import day2  # noqa: E402
from logpulse.ui import advisor_ui, mcp_ui, overview  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEV_COLOR = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#fbb315"}
SEV_ICON = {"High": "▲ High", "Medium": "◆ Medium", "Low": "● Low"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="LogPulse", layout="wide", page_icon="📈")

CSS = """
<style>
.block-container {padding-top: 3rem; max-width: 1500px}
.lp-hero {background: linear-gradient(120deg, #14213d 0%, #1f3a6e 100%); color: #fff; border-radius: 14px;
          padding: 18px 24px; margin-bottom: 10px}
.lp-hero h1 {color: #fff; font-size: 1.7rem; margin: 0; padding: 0}
.lp-hero p {color: #d6deee; margin: 4px 0 10px; font-size: .95rem}
.lp-flow {display: flex; gap: 6px; flex-wrap: wrap; align-items: center}
.lp-chip {background: #22345c; border: 1px solid #3a5288; border-radius: 999px; padding: 3px 12px; font-size: .82rem;
          color: #fff}
.lp-arrow {color: #9fb3d9}
.lp-motto {float: right; color: #ffd27a; font-weight: 600; font-size: .9rem}
.lp-stage {background: #fff; border: 1px solid #e3e7ee; border-top: 4px solid #1f5fbf; border-radius: 12px;
           padding: 12px 14px; height: 100%; min-height: 190px}
.lp-stage-t {font-weight: 700; font-size: 1rem; margin-bottom: 6px}
.lp-kv {display: flex; justify-content: space-between; gap: 8px; font-size: .86rem; padding: 3px 0;
        border-bottom: 1px dashed #edf0f5}
.lp-kv span {color: #6b7489} .lp-kv b {text-align: right}
.lp-stage-w {color: #1f5fbf; font-size: .78rem; margin-top: 8px}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e7ee; border-radius: 10px; padding: 8px 12px}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 12px}
.stTabs [data-baseweb="tab-list"] {gap: 2px; background: #fff; border-radius: 10px; padding: 2px 6px;
                                   border: 1px solid #e3e7ee}
.stTabs [data-baseweb="tab"] {padding: 6px 10px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def style(fig, height=260):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=70, b=10), plot_bgcolor="#ffffff",
                      paper_bgcolor="#ffffff", font=dict(color=INK, size=12), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=INK2), title_text=""),
                      title=dict(y=0.97, yanchor="top"))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    return fig


def p(ds, name):
    return (processed(ds) / name).as_posix()


@st.cache_data
def load_json(path: str):
    f = Path(path)
    return json.loads(f.read_text()) if f.exists() else None


NICE = [5, 10, 15, 30, 60, 300, 600, 900, 1800, 3600, 3 * 3600, 6 * 3600, 12 * 3600, 86400]


@st.cache_data
def display_bucket(ds: str) -> int:
    """Seconds per plotted point so a chart has at most ~600 points (rates are summed per bucket, not averaged)."""
    t0, t1 = query(f"SELECT min(start), max(start) FROM read_parquet('{p(ds, 'units.parquet')}')").iloc[0]
    span = (t1 - t0).total_seconds()
    return next((b for b in NICE if span / b <= 600), NICE[-1])


@st.cache_data
def timeline(ds: str) -> pd.DataFrame:
    b = display_bucket(ds)
    return query(f"""SELECT time_bucket(INTERVAL '{b} seconds', u.start) AS t, sum(n_lines) AS lines,
                       sum(n_error) AS errors, sum(n_error) / sum(n_lines) AS error_rate, count(*) AS units,
                       max(CASE a.severity WHEN 'High' THEN 3 WHEN 'Medium' THEN 2 WHEN 'Low' THEN 1 ELSE 0 END) AS sev
                    FROM read_parquet('{p(ds, 'units.parquet')}') u
                    LEFT JOIN read_parquet('{p(ds, 'anomalies.parquet')}') a USING (unit_id)
                    GROUP BY 1 ORDER BY 1""")


@st.cache_data
def top_event_types(ds: str, k: int = 5) -> pd.DataFrame:
    b = display_bucket(ds)
    tpl = pd.read_parquet(p(ds, "templates.parquet")).nlargest(k, "count")
    cols = ", ".join(f'sum("{t}") AS "{t}"' for t in tpl["template_id"])
    df = query(f"""SELECT time_bucket(INTERVAL '{b} seconds', u.start) AS t, {cols}
                   FROM read_parquet('{p(ds, 'counts.parquet')}') c
                   JOIN read_parquet('{p(ds, 'units.parquet')}') u USING (unit_id) GROUP BY 1 ORDER BY 1""")
    long = df.melt("t", var_name="template_id", value_name="lines")
    names = dict(zip(tpl["template_id"], tpl["template_id"] + " " + tpl["name"].str[:40]))
    long["event_type"] = long["template_id"].map(names)
    return long


GLOSSARY_FILE = ROOT / "docs" / "PROJECT-CONTEXT.md"


@st.cache_data
def glossary() -> dict[str, str]:
    """Section 13 of PROJECT-CONTEXT.md, split by its ### sub-headings (single source for all explanations)."""
    text = GLOSSARY_FILE.read_text(encoding="utf-8")
    text = text[text.index("## 13. Glossary"):]
    parts = {}
    for chunk in text.split("\n### ")[1:]:
        title, _, body = chunk.partition("\n")
        parts[title.split(" ", 1)[1].strip()] = body.strip()
    return parts


def explain(*sections: str) -> None:
    """A collapsed 'What am I looking at?' box with the matching glossary parts."""
    g = glossary()
    with st.expander("ℹ️ What am I looking at? (terms explained)"):
        for sec in sections:
            for title, body in g.items():
                if title.startswith(sec):
                    st.markdown(f"**{title}**\n\n{body}")


def human(n) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n:,}"


ready = [d for d in DATASETS if (processed(d) / "profile.json").exists()]
st.sidebar.title("LogPulse")
st.sidebar.caption("Agents decide · tools compute · code gates")
if not ready:
    st.error(f"No processed dataset found under {processed('x').parent}. Run the pipeline first "
             "(python -m logpulse.cli all --dataset <name>) or set LOGPULSE_DATA in .env.")
    st.stop()
st.session_state.setdefault("ds_pick", "bgl" if "bgl" in ready else ready[0])
ds = st.sidebar.selectbox("Dataset", ready, key="ds_pick")
if SHARE_MODE:       # public link: visitors can look, but cannot run anything or overwrite results
    st.sidebar.info("Shared view (read-only). Results were produced on the team's laptop.")
else:
    no_llm = st.sidebar.toggle("No LLM (rules path)", value=True)
    if st.sidebar.button("Run agents now"):
        from logpulse.agents.graph import run_agents
        with st.spinner("Orchestrator → Parser → Log Analysis → Correlation → Prediction → Critic/Skeptic → Gate"):
            run_agents(ds, no_llm=no_llm)
        st.cache_data.clear()
st.sidebar.markdown("**Mode:** " + ("labelled (real labels)" if ds in LABELLED else
                                    "unlabelled: results are SYNTHETIC / PSEUDO"))

labels_note = "real labels" if ds in LABELLED else "no labels: results SYNTHETIC / UNSUPERVISED"
st.markdown(f"""<div class="lp-hero"><span class="lp-motto">Agents decide · tools compute · code gates</span>
<h1>LogPulse – predictive incident intelligence</h1>
<p>Six real system logs · 7 agents (LangGraph) · every number checked by code · now viewing <b>{ds}</b> ({labels_note})</p>
<div class="lp-flow"><span class="lp-chip">1 Understand</span><span class="lp-arrow">→</span>
<span class="lp-chip">2 Detect</span><span class="lp-arrow">→</span><span class="lp-chip">3 Correlate</span>
<span class="lp-arrow">→</span><span class="lp-chip">4 Predict</span><span class="lp-arrow">→</span>
<span class="lp-chip">5 Recommend</span><span class="lp-arrow">→</span><span class="lp-chip">Human approves</span></div></div>""",
            unsafe_allow_html=True)

prof = load_json(p(ds, "profile.json"))
has_detect = (processed(ds) / "anomalies.parquet").exists()
tabs = st.tabs(["Overview", "Profile", "Timeline", "Anomalies", "Findings (agents)", "Incidents & chains", "Causal graph",
                "Risk & prediction", "Advisor", "MCP", "Evaluation", "Agent trace", "Glossary"])

# ---------------- Overview ----------------
with tabs[0]:
    overview.overview_tab(ready, ds)

# ---------------- Profile ----------------
with tabs[1]:
    st.subheader(f"{ds}: {prof['file']}")
    explain("From raw lines", "Units, splits")
    c = st.columns(6)
    c[0].metric("Lines parsed", human(prof["lines_parsed"]))
    c[1].metric("Unparsed", f"{prof['unparsed_rate']:.3%}")
    c[2].metric("Time span (days)", prof["span_days"])
    c[3].metric("Components", prof["components"])
    c[4].metric("Event types", prof["templates"], f"{prof['templates_new_after_freeze']} new after freeze",
                delta_color="off")
    c[5].metric("Parse time (s)", prof["parse_seconds"])
    st.caption(f"{prof['time_start']} → {prof['time_end']} · split: train < {prof['split']['train_end']} ≤ val < "
               f"{prof['split']['val_end']} ≤ test")
    pa = load_json((artifacts(ds) / "parser_accuracy.json").as_posix())
    if pa:
        st.markdown(f"**Parser accuracy (LogHub 2k sample):** grouping {pa['grouping_accuracy']:.3f}, "
                    f"parsing {pa['parsing_accuracy']:.3f} ({pa['found_templates']} found vs {pa['true_templates']} true)")
    if prof["labels"]:
        st.markdown("**Labels:** " + ", ".join(f"{k} = {v}" for k, v in prof["labels"].items()))
    for n in prof["notes"]:
        st.info(n)
    a, b, c2 = st.columns(3)
    a.markdown("**Levels**")
    a.dataframe(pd.DataFrame(prof["levels"].items(), columns=["level", "lines"]), hide_index=True)
    b.markdown("**Top components**")
    b.dataframe(pd.DataFrame(prof["top_components"]), hide_index=True)
    c2.markdown("**Event categories (rules)**")
    c2.dataframe(pd.DataFrame(prof["event_categories"].items(), columns=["category", "lines"]), hide_index=True)
    st.markdown("**Top event types (Drain3 templates)**")
    st.dataframe(pd.read_parquet(p(ds, "templates.parquet")).nlargest(25, "count"), hide_index=True,
                 use_container_width=True)

# ---------------- Timeline ----------------
with tabs[2]:
    if not (processed(ds) / "units.parquet").exists():
        st.warning("Run `chunk` first.")
    else:
        explain("Units, splits", "The detectors")
        tl = timeline(ds)
        ch = load_json((artifacts(ds) / "chunking.json").as_posix())
        unit = "sessions" if ch["unit_type"] == "session" else f"{ch['window_s']} s windows"
        st.caption(f"{ch['n_units']:,} units ({unit}), plotted per {display_bucket(ds)} s bucket. "
                   "Marker = the worst anomaly in the bucket (colour + shape + legend = severity).")
        fig = go.Figure(go.Scatter(x=tl["t"], y=tl["lines"], mode="lines", line=dict(color=SERIES[0], width=2),
                                   name="lines"))
        for lvl, name in [(3, "High"), (2, "Medium"), (1, "Low")]:
            m = tl[tl["sev"] == lvl]
            fig.add_trace(go.Scatter(x=m["t"], y=m["lines"], mode="markers", name=SEV_ICON[name],
                                     marker=dict(color=SEV_COLOR[name], size=9, line=dict(color="#fff", width=2),
                                                 symbol={"High": "triangle-up", "Medium": "diamond", "Low": "circle"}[name])))
        st.plotly_chart(style(fig.update_layout(title="Volume (lines per bucket)")), use_container_width=True)
        fig = go.Figure(go.Scatter(x=tl["t"], y=tl["error_rate"], mode="lines", line=dict(color=SERIES[1], width=2),
                                   name="error rate"))
        st.plotly_chart(style(fig.update_layout(title="Error rate (error lines / lines)", showlegend=False)),
                        use_container_width=True)
        ev = top_event_types(ds)
        fig = px.line(ev, x="t", y="lines", color="event_type", color_discrete_sequence=SERIES)
        fig.update_traces(line=dict(width=2))
        st.plotly_chart(style(fig.update_layout(title="Top 5 event types (lines per bucket)"), 320),
                        use_container_width=True)

# ---------------- Anomalies ----------------
with tabs[3]:
    if not has_detect:
        st.warning("Run `detect` first.")
    else:
        explain("The detectors", "Evidence and explanations")
        an = tools.get_anomalies(ds, top_k=20)
        allan = query(f"""SELECT a.anomaly_id, a.unit_id, a.start, a.severity, a.score, a.detectors, u.split, u.label
                          FROM read_parquet('{p(ds, 'anomalies.parquet')}') a
                          JOIN read_parquet('{p(ds, 'units.parquet')}') u USING (unit_id)
                          ORDER BY CASE a.severity WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END,
                                   len(a.detectors) DESC, a.score DESC, a.start""")
        f1, f2 = st.columns(2)
        sev = f1.multiselect("Severity", ["High", "Medium", "Low"], ["High", "Medium", "Low"])
        spl = f2.multiselect("Split", ["train", "val", "test"], ["test"])
        view = allan[allan["severity"].isin(sev) & allan["split"].isin(spl)]
        view = view.assign(severity=view["severity"].map(SEV_ICON),
                           detectors=view["detectors"].map(lambda d: "+".join(d)))
        st.caption(f"{len(allan):,} anomalies in total; {len(view):,} match the filters")
        st.dataframe(view.head(500), hide_index=True, use_container_width=True)
        aid = st.selectbox("Open anomaly", view["anomaly_id"].head(500))
        if aid:
            rep = tools.get_anomaly_report(ds, aid)
            a = rep.anomaly
            st.markdown(f"### {SEV_ICON[a.severity]} · {a.unit_id} · {rep.split} split"
                        + ("" if rep.label is None else f" · label {rep.label}"))
            st.markdown(f"**Detectors:** {', '.join(a.detectors)} · **score** {a.score} (× threshold) · "
                        f"{a.start} → {a.end}")
            st.write(a.reason)
            left, right = st.columns(2)
            with left:
                if rep.shap_top_k:
                    sh = pd.DataFrame([s.model_dump() for s in rep.shap_top_k])
                    sh["label"] = sh["template_id"] + " " + sh["template_text"].str[:45]
                    fig = px.bar(sh.iloc[::-1], x="value", y="label", orientation="h",
                                 color_discrete_sequence=[SERIES[0]], hover_data=["count"])
                    st.plotly_chart(style(fig.update_layout(title="SHAP: push towards anomalous", yaxis_title="",
                                                            xaxis_title="SHAP value"), 280), use_container_width=True)
                else:
                    st.caption("SHAP is computed for the top 200 anomalies only.")
            with right:
                cf = rep.counterfactual
                if cf:
                    st.markdown("**Counterfactual: what would make it normal**")
                    st.dataframe(pd.DataFrame([s.model_dump() for s in cf.steps]), hide_index=True)
                    st.markdown(f"score {cf.score_before:.3f} → {cf.score_after:.3f} (threshold {cf.threshold:.3f}) · "
                                + ("back to normal ✓" if cf.reached_normal else "still above threshold"))
            st.markdown("**Evidence**")
            for e in rep.evidence:
                with st.expander(f"{e.evidence_id} · {e.kind}"):
                    st.write(e.summary)
                    st.code(e.ref, language=None)
                    if e.kind == "log_lines":
                        lines = tools.get_raw_lines(ds, e.evidence_id)
                        st.code("\n".join(f"{x['line_no']:>9}  {x['text']}" for x in lines), language=None)

# ---------------- Findings ----------------
with tabs[4]:
    fnd = load_json(p(ds, "findings.json"))
    if not fnd:
        st.warning("Run the agents (sidebar) first.")
    else:
        explain("Agents", "Early signals")
        st.markdown(f"**Generated by:** {fnd['generated_by']} · **Critic:** {fnd['critic']['verdict']} "
                    f"after {fnd['critic']['rounds']} round(s) · **Code gate:** "
                    + ("passed ✓" if fnd["gate"]["passed"] else "failed → rules-only summary"))
        st.markdown("#### Top anomalies")
        all_ids = []
        for f in fnd["top_anomalies"]:
            st.markdown(f"- {f['text']}  \n  <small>evidence: {', '.join(f['evidence_ids'])}</small>",
                        unsafe_allow_html=True)
            all_ids += f["evidence_ids"]
        st.markdown("#### Early signals")
        es = fnd["early_signals_summary"]
        st.caption(es["mode"])
        if "chance_rate" in es:
            c = st.columns(4)
            c[0].metric("Bursts", es["bursts"])
            c[1].metric("With an earlier flag", f"{es['early_flag_rate']:.1%}")
            c[2].metric("Chance rate", "—" if es["chance_rate"] is None else f"{es['chance_rate']:.1%}")
            c[3].metric("Median lead (min)", es["median_lead_minutes"])
            if es["chance_rate"] is not None and es["early_flag_rate"] <= es["chance_rate"]:
                st.warning("Early-flag rate is not above chance here: these flags are not a reliable early warning.")
        for f in fnd["early_signals"]:
            st.markdown(f"- {f['text']}  \n  <small>evidence: {', '.join(f['evidence_ids'])}</small>",
                        unsafe_allow_html=True)
            all_ids += f["evidence_ids"]
        all_ids += day2.findings_day2(ds, fnd)
        st.markdown("#### Affected components (evidence lines of the top anomalies)")
        st.dataframe(pd.DataFrame(fnd["affected_components"]), hide_index=True)
        st.markdown("#### Open an evidence ID")
        eid = st.selectbox("Evidence ID", sorted(set(all_ids)))
        if eid:
            e = tools.get_evidence(ds, eid)
            st.write(f"**{day2.kind_label(e['kind'])}**: {e['summary']}")
            st.code(e["ref"], language=None)
            if e["kind"] == "log_lines":
                st.code("\n".join(f"{x['line_no']:>9}  {x['text']}" for x in tools.get_raw_lines(ds, eid)),
                        language=None)

# ---------------- Day 2 (Milestone 3a) ----------------
with tabs[5]:
    explain("Day 2")
    day2.incidents_tab(ds)
with tabs[6]:
    explain("Day 2")
    day2.causal_tab(ds)
with tabs[7]:
    explain("Day 2")
    day2.risk_tab(ds)
with tabs[8]:
    advisor_ui.advisor_tab(ds)
with tabs[9]:
    mcp_ui.mcp_tab(ds)

# ---------------- Evaluation ----------------
with tabs[10]:
    ev = load_json(p(ds, "evaluation.json"))
    thr = load_json((artifacts(ds) / "thresholds.json").as_posix())
    if not ev:
        st.warning("Run `evaluate` first.")
    else:
        explain("Measuring results", "The detectors")
        st.caption(ev["split_rule"])
        for key in ["labelled", "pseudo"]:
            if key in ev:
                r = ev[key]
                st.markdown(f"#### {r['mode']}")
                if key == "pseudo":
                    st.caption(r["rule"])
                df = pd.DataFrame(r["detectors"]).T.reset_index().rename(columns={"index": "detector"})
                st.dataframe(df, hide_index=True, use_container_width=True)
        s = ev["synthetic"]
        st.markdown(f"#### {s['mode']}")
        st.caption(f"{s['per_kind_n']} test units per kind · clean units flagged: {s['clean_flag_rate']:.1%} · "
                   f"{s['note']}")
        st.dataframe(pd.DataFrame(s["per_detector"]).T.join(
            pd.DataFrame(s["detection_rate"]).T), use_container_width=True)
        if thr:
            st.markdown("#### Frozen thresholds (chosen on validation)")
            st.dataframe(pd.DataFrame(thr).T, use_container_width=True)

# ---------------- Trace ----------------
with tabs[11]:
    tp = RUNS_DIR / f"{ds}_latest.jsonl"
    if not tp.exists():
        st.warning("No agent run yet.")
    else:
        rows = [json.loads(x) for x in tp.read_text().splitlines() if x.strip()]
        df = pd.DataFrame(rows)
        df["t"] = (df["t"] - df["t"].iloc[0]).round(3)
        st.dataframe(df[["t", "node", "action"]].assign(detail=[json.dumps({k: v for k, v in r.items()
                                                                            if k not in ("t", "node", "action")},
                                                                           default=str)[:300] for r in rows]),
                     hide_index=True, use_container_width=True)

# ---------------- Glossary ----------------
with tabs[12]:
    st.caption("Source: docs/PROJECT-CONTEXT.md section 13 (edit it there).")
    for title, body in glossary().items():
        st.markdown(f"### {title}\n\n{body}")
