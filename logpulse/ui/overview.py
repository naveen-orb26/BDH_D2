"""Overview tab (Phase 5): one row per dataset – risk now, alarms, incidents, Advisor verdict – and a button that
opens that dataset. Demo flow: Overview -> Incidents & chains -> Risk & prediction -> Advisor."""
import json

import pandas as pd
import streamlit as st

from logpulse.agents import tools
from logpulse.common.config import LABELLED, artifacts, processed
from logpulse.ui import health

LEVEL_ICON = {"High": "▲ High", "Medium": "◆ Medium", "Low": "● Low"}


@st.cache_data
def _row(ds: str) -> dict:
    prof = json.loads((processed(ds) / "profile.json").read_text())
    row = {"dataset": ds, "labels": "real" if ds in LABELLED else "UNSUPERVISED / SYNTHETIC",
           "lines": prof["lines_parsed"], "days": prof["span_days"]}
    an = pd.read_parquet(processed(ds) / "anomalies.parquet", columns=["unit_id", "severity"])
    units = pd.read_parquet(processed(ds) / "units.parquet", columns=["unit_id", "split"])
    an = an.merge(units, on="unit_id")
    row["High anomalies (test)"] = int(((an["severity"] == "High") & (an["split"] == "test")).sum())
    if (processed(ds) / "incidents.parquet").exists():
        inc = pd.read_parquet(processed(ds) / "incidents.parquet")
        row["incidents (test)"] = int((inc["split"] == "test").sum())
        top = tools.list_incidents(ds, 1, split="test")
        if top.empty:
            top = tools.list_incidents(ds, 1)
        row["biggest incident"] = top["incident_id"].iloc[0] if len(top) else "–"
    if (processed(ds) / "risk.parquet").exists():
        r = pd.read_parquet(processed(ds) / "risk.parquet", columns=["split", "risk", "level", "risk_kind"])
        last = r.iloc[-1]
        row["risk now"] = LEVEL_ICON.get(last["level"], last["level"])
        row["score now"] = round(float(last["risk"]), 3)
        row["High alarms (test)"] = int(((r["split"] == "test") & (r["level"] == "High")).sum())
        row["risk kind"] = "probability" if ds in LABELLED else "UNSUPERVISED percentile"
        pred = json.loads((artifacts(ds) / "prediction.json").read_text())
        row["enough test episodes"] = "yes" if pred.get("enough_test_episodes", True) else "no (< 5)"
    try:
        from logpulse.agents import advisor
        a = advisor.ask(ds, "What should I do?", use_llm=False)
        row["Advisor"] = (f"{a['actions'][0]['runbook_id']} · {a['actions'][0]['confidence']}" if a["actions"]
                          else "withheld (weak evidence)")
    except Exception as e:                       # overview must never break because one dataset is incomplete
        row["Advisor"] = f"n/a ({type(e).__name__})"
    return row


def _open(ds: str):
    st.session_state["ds_pick"] = ds


def overview_tab(ready: list[str], current: str):
    st.caption("All six systems on one screen. Risk = calibrated probability on the labelled sets (HDFS, BGL); "
               "on the other four it is an UNSUPERVISED percentile and results are SYNTHETIC. Click **Open** to "
               "load a dataset, then follow the tabs: Incidents & chains → Risk & prediction → Advisor.")
    rows = [_row(d) for d in ready]
    st.markdown("### System health – all six systems")
    cols = st.columns(3)
    for k, r in enumerate(rows):
        with cols[k % 3].container(border=True):
            lvl = str(r.get("risk now", "–"))
            colour = {"▲": "#dc3c3d", "◆": "#f18a59", "●": "#2e8b57"}.get(lvl[:1], "#6b7489")
            hl = health.system_health(r["dataset"])
            kv = {"Health score": f"{hl['health']:.0f}/100 · {hl['level']}",
                  "Worst service": f"{hl['worst']} ({hl['worst_health']:.0f})",
                  "High alarms (test)": f"{r.get('High alarms (test)', 0):,}",
                  "Incidents (test)": f"{r.get('incidents (test)', 0):,}", "Advisor": r["Advisor"]}
            rows_html = "".join(f"<div class='lp-kv'><span>{a}</span><b>{b}</b></div>" for a, b in kv.items())
            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:baseline'>"
                        f"<b style='font-size:1.1rem'>{r['dataset']}</b><small style='color:#6b7489'>{r['labels']}</small></div>"
                        f"<div style='font-size:1.35rem;font-weight:700;color:{colour};margin:4px 0'>{lvl}"
                        f"<small style='font-size:.75rem;color:#6b7489;font-weight:400'> risk now · {r.get('risk kind', '')}</small></div>"
                        f"{rows_html}", unsafe_allow_html=True)
            st.button("Open" if r["dataset"] != current else "Open (current)", key=f"ov_open_{r['dataset']}",
                      on_click=_open, args=(r["dataset"],), disabled=r["dataset"] == current,
                      use_container_width=True)
    story(current)
    with st.expander("All datasets as a table"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ======================= End-to-end story for one dataset =======================
@st.cache_data
def _stages(ds: str) -> dict:
    """The five stages of the Bosch flow for one dataset, each with its headline numbers (all read from outputs)."""
    prof = json.loads((processed(ds) / "profile.json").read_text())
    ev = json.loads((processed(ds) / "evaluation.json").read_text())
    an = pd.read_parquet(processed(ds) / "anomalies.parquet", columns=["severity"])
    out = {"understand": {"Lines": f"{prof['lines_parsed']:,}", "Event types": f"{prof['templates']:,}",
                          "Parsed": f"{1 - prof['unparsed_rate']:.2%}", "Span": f"{prof['span_days']} days"}}
    det = {"Anomalies": f"{len(an):,}", "High": f"{int((an['severity'] == 'High').sum()):,}"}
    if "labelled" in ev:
        best = max(ev["labelled"]["detectors"].items(), key=lambda kv: kv[1]["f1"])
        det["Best test F1"] = f"{best[1]['f1']:.3f} ({best[0]})"
    elif "pseudo" in ev:
        det["F1 vs pseudo-labels"] = f"{ev['pseudo']['detectors']['vote_any_unsupervised']['f1']:.3f}"
    det["Injected caught"] = f"{ev['synthetic']['detection_rate']['unseen_event']['vote_any_unsupervised']:.0%} (SYNTHETIC)"
    out["detect"] = det
    cs = tools.correlation_summary(ds)
    inc = pd.read_parquet(processed(ds) / "incidents.parquet")
    top = tools.list_incidents(ds, 1, split="test")
    if top.empty:
        top = tools.list_incidents(ds, 1)
    iid = top["incident_id"].iloc[0]
    rc = tools.root_causes(ds, iid)
    out["correlate"] = {"Incidents": f"{len(inc):,}", "Stable links": f"{cs['kept_stable']}",
                        "Confirmed on test": f"{cs['kept_and_test_confirmed']}",
                        "Top origin": (rc[0]["template_id"] if rc else "–")}
    pred = json.loads((artifacts(ds) / "prediction.json").read_text())
    h = str(pred["recommended_horizon_min"])
    test = pred["per_horizon"][h]["test"]
    name = next((k for k in test if k.startswith("hazard frozen")), None) or next(iter(test))
    risk = tools.risk_at(ds)
    pr = {"Risk now": LEVEL_ICON.get(risk["level"], risk["level"]), "Horizon": f"{h} min",
          "Lift vs chance": f"{test[name]['lift_vs_chance']:.2f}" + ("" if ds in LABELLED else " (UNSUP.)")}
    block = artifacts(ds) / "block_prediction.json"
    if block.exists():
        b = json.loads(block.read_text())
        pr["Blocks caught early"] = f"{b['per_prefix'][str(b['recommended_prefix'])]['early']['early_recall']:.0%}"
    if not pred.get("enough_test_episodes", True):
        pr["Note"] = "< 5 test episodes"
    out["predict"] = pr
    from logpulse.agents import advisor
    a = advisor.ask(ds, "What should I do?", incident_id=iid, use_llm=False)
    out["recommend"] = ({"Runbook": a["actions"][0]["runbook_id"], "Confidence": a["actions"][0]["confidence"],
                         "Actions": str(len(a["actions"])), "Status": "waiting for approval"} if a["actions"]
                        else {"Runbook": "withheld", "Why": "no trigger event matched"})
    out["incident"], out["advice"] = iid, a
    return out


STAGES = [("understand", "1 · Understand", "Profile · Timeline"), ("detect", "2 · Detect", "Anomalies · Evaluation"),
          ("correlate", "3 · Correlate", "Incidents & chains · Causal graph"),
          ("predict", "4 · Predict", "Risk & prediction"), ("recommend", "5 · Recommend", "Advisor · MCP")]


@st.cache_data
def _advice(ds: str, iid: str) -> dict:
    from logpulse.agents import advisor
    return advisor.ask(ds, "What should I do?", incident_id=iid, use_llm=False)


def story(ds: str):
    st.markdown(f"### End to end on **{ds}**")
    st.caption("The Bosch flow in one row: understand → detect → correlate → predict → recommend. Every number "
               "below is computed by code; the tab names show where to drill down.")
    s = _stages(ds)
    cols = st.columns(5)
    for col, (key, title, where) in zip(cols, STAGES):
        items = "".join(f"<div class='lp-kv'><span>{k}</span><b>{v}</b></div>" for k, v in s[key].items())
        col.markdown(f"<div class='lp-stage'><div class='lp-stage-t'>{title}</div>{items}"
                     f"<div class='lp-stage-w'>→ {where}</div></div>", unsafe_allow_html=True)

    service_section(ds)

    top = tools.list_incidents(ds, 10, split="test")
    if top.empty:
        top = tools.list_incidents(ds, 10)
    label = {r.incident_id: f"{r.incident_id} · {r.n_anomalies:,} anomalies · {str(r.start)[:16]}" for r in top.itertuples()}
    iid = st.selectbox("Incident (10 biggest in the test period; every incident has its own graph)", list(label),
                       format_func=label.get, key=f"ov_inc_{ds}")
    a = _advice(ds, iid)
    r = tools.get_incident(ds, iid)
    st.markdown(f"#### Incident `{iid}` · {r['start']} → {r['end']} · {r['n_anomalies']:,} anomalies "
                f"({r['n_high']:,} High)")
    left, right = st.columns([3, 2])
    with left:
        from logpulse.ui.day2 import evidence_graph
        evidence_graph(ds, iid, where="overview")
    with right:
        st.markdown("**Advisor recommendation** (rules path; ask follow-ups in the Advisor tab)")
        st.write(a["answer"].split("\n\n")[0])
        for k, act in enumerate(a["actions"][:4]):
            st.markdown(f"{k + 1}. {act['action']}  \n<small>`{act['runbook_id']}` · confidence "
                        f"**{act['confidence']}** · proposed, waits for approval</small>", unsafe_allow_html=True)
        if a["actions"]:
            st.caption(a["actions"][0]["expected_impact"])
        st.caption("Evidence: " + ", ".join(a["evidence_ids"][:6]))


HEALTH_COLOR = {"Healthy": "#2e8b57", "Watch": "#f2a600", "Unhealthy": "#dc3c3d"}


def service_section(ds: str):
    import plotly.graph_objects as go
    df = health.service_health(ds)
    sh = health.system_health(ds)
    st.markdown(f"#### Service health on **{ds}** – system score **{sh['health']:.0f}/100 ({sh['level']})** · "
                f"{sh['unhealthy']} unhealthy, {sh['watch']} to watch, of {sh['services']} services")
    st.caption("Health (0–100, test period) is a ranking aid we defined, not a probability: 100 minus up to 40 for "
               "problem lines above that service's own normal (train), up to 40 for lines inside High/Medium "
               "anomalies, up to 20 for new event types. ≥ 80 Healthy · 50–80 Watch · < 50 Unhealthy. The system "
               "score weights services by their lines. Health = how the service looks now; risk = chance of a "
               "failure soon." + ("" if ds in LABELLED else " UNSUPERVISED: no labels for this system."))
    show = df.head(12).iloc[::-1]
    lab = show["component"].str[:34] + show["note"].map(lambda n: " *" if n else "")
    fig = go.Figure(go.Bar(x=show["health"].clip(lower=1), y=lab, orientation="h",
                           text=show["health"].map(lambda v: f"{v:.0f}"), textposition="outside",
                           marker_color=show["level"].map(HEALTH_COLOR), marker_line=dict(color="#fff", width=2),
                           customdata=show[["test_lines", "minus_problems", "minus_anomalies", "minus_new_types", "level"]],
                           hovertemplate="%{y}: %{x:.0f}/100 (%{customdata[4]})<br>%{customdata[0]:,} test lines<br>"
                                         "−%{customdata[1]} problems · −%{customdata[2]} anomalies · "
                                         "−%{customdata[3]} new types<extra></extra>"))
    fig.update_layout(height=60 + 24 * len(show), margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#fff",
                      paper_bgcolor="#fff", xaxis=dict(range=[0, 108], title="health score (lowest first)",
                                                       gridcolor="#e7e7e7"),
                      title=dict(text="Lowest-scoring services (* = fewer than 50 test lines)", font=dict(size=13)))
    a, b = st.columns([3, 2])
    a.plotly_chart(fig, use_container_width=True, key=f"svc_health_{ds}")
    with b:
        st.dataframe(df[["component", "health", "level", "test_lines", "minus_problems", "minus_anomalies",
                         "minus_new_types", "note"]], hide_index=True, use_container_width=True, height=330)
