"""Day 2 dashboard tabs (Milestone 3a, design v2): Incidents & chains, Causal graph, Risk & prediction.
Read-only: Parquet/JSON written by `python -m logpulse.cli correlate`, findings written by the agents.
Wording rule: edges "precede and predict", never "cause" (hard rule 11). Unlabelled = UNSUPERVISED (hard rule 4)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.agents import tools
from logpulse.common.config import LABELLED, artifacts, processed

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9a9a9a"
SEV_COLOR = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#fbb315"}
SEV_ICON = {"High": "▲ High", "Medium": "◆ Medium", "Low": "● Low"}
SEV_SYMBOL = {"High": "triangle-up", "Medium": "diamond", "Low": "circle"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
REFUTED = "#dc3c3d"
KIND_LABEL = {"root_cause": "origin candidate"}       # hard rule 11: no "cause" in UI text


def kind_label(k: str) -> str:
    return KIND_LABEL.get(k, k)


def _style(fig, height=300, title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=60 if title else 20, b=10), plot_bgcolor="#ffffff",
                      paper_bgcolor="#ffffff", font=dict(color=INK, size=12), title=title,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=INK2), title_text=""))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    return fig


def _pq(ds, name) -> Path:
    return processed(ds) / f"{name}.parquet"


def _art(ds, name):
    f = artifacts(ds) / name
    return json.loads(f.read_text()) if f.exists() else None


@st.cache_data
def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data
def _names(ds: str) -> dict:
    t = pd.read_parquet(_pq(ds, "templates"), columns=["template_id", "name"])
    return dict(zip(t["template_id"], t["name"].fillna("")))


def _ready(ds) -> bool:
    if not _pq(ds, "incidents").exists() or not (artifacts(ds) / "prediction.json").exists():
        st.warning("Day 2 outputs missing. Run `python -m logpulse.cli correlate --dataset " + ds + "`, then the agents.")
        return False
    return True


def _evidence_box(ds, ids: list[str], title="Evidence"):
    ids = [i for i in dict.fromkeys(ids) if i]
    if not ids:
        return
    st.markdown(f"**{title}**")
    for eid in ids:
        e = tools.get_evidence(ds, eid)
        if not e:
            continue
        with st.expander(f"{eid} · {kind_label(e['kind'])}"):
            st.write(e["summary"])
            st.code(e["ref"], language=None)
            if e["kind"] == "log_lines":
                st.code("\n".join(f"{x['line_no']:>9}  {x['text']}" for x in tools.get_raw_lines(ds, eid)), language=None)


def _findings(ds):
    f = processed(ds) / "findings.json"
    return json.loads(f.read_text()) if f.exists() else None


# ======================= Incidents & chains =======================
def incidents_tab(ds: str):
    if not _ready(ds):
        return
    inc = _read(_pq(ds, "incidents").as_posix())
    links = _read(_pq(ds, "incident_links").as_posix())
    names = _names(ds)
    kind = inc["kind"].iloc[0] if len(inc) else "burst"
    st.caption("An incident = anomalies that belong to the same failure. "
               + ("HDFS: a *failure mode* = flagged blocks with the same two top event types (HDFS failures do not come "
                  "in bursts)." if kind == "failure_mode" else
                  "A *burst* = High/Medium flags close in time (gap ≤ 30 min) with overlapping event types."))
    c = st.columns(5)
    c[0].metric("Incidents", f"{len(inc):,}")
    for k, s in enumerate(["train", "val", "test"]):
        c[k + 1].metric(f"in {s}", f"{int((inc['split'] == s).sum()):,}")
    c[4].metric("Incident links", f"{len(links):,}")

    # incidents over time: x = start, y = anomalies in the incident (log), shape+colour = worst severity
    fig = go.Figure()
    for sev in ["High", "Medium"]:
        m = inc[inc["max_severity"] == sev]
        fig.add_trace(go.Scattergl(
            x=m["start"], y=m["n_anomalies"], mode="markers", name=SEV_ICON[sev],
            marker=dict(color=SEV_COLOR[sev], size=9, symbol=SEV_SYMBOL[sev], line=dict(color="#fff", width=2)),
            customdata=np.stack([m["incident_id"], m["split"], m["duration_min"],
                                 m["top_event_types"].map(lambda t: ", ".join(t[:3]))], axis=-1),
            hovertemplate="%{customdata[0]}<br>%{x}<br>%{y} anomalies · %{customdata[1]} split<br>"
                          "%{customdata[2]} min · types %{customdata[3]}<extra></extra>"))
    fig.update_yaxes(type="log", title="anomalies in the incident (log scale)",
                     tickvals=[1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000])
    st.plotly_chart(_style(fig, 300, "Incidents over time (size of each incident)"), use_container_width=True)

    f1, f2 = st.columns([1, 3])
    spl = f1.selectbox("Split", ["test", "val", "train", "all"], key=f"inc_split_{ds}")
    view = inc if spl == "all" else inc[inc["split"] == spl]
    view = view.assign(linked=view["incident_id"].isin(set(links["src_incident"]) | set(links["dst_incident"])))
    view = view.sort_values(["n_anomalies", "n_high", "incident_id"], ascending=[False, False, True])
    table = view.assign(severity=view["max_severity"].map(SEV_ICON),
                        event_types=view["top_event_types"].map(lambda t: ", ".join(t[:4])))[
        ["incident_id", "start", "duration_min", "n_anomalies", "n_high", "severity", "linked", "event_types"]]
    f2.caption(f"{len(view):,} incidents in this split, biggest first")
    st.dataframe(table.head(300), hide_index=True, use_container_width=True)
    if view.empty:
        return
    iid = st.selectbox("Open incident", view["incident_id"].head(300), key=f"inc_open_{ds}")
    r = tools.get_incident(ds, iid)
    st.markdown(f"### {SEV_ICON[r['max_severity']]} · {iid} · {r['split']} split")
    st.markdown(f"{r['kind']} · {r['start']} → {r['end']} ({r['duration_min']} min) · **{r['n_anomalies']:,}** "
                f"High/Medium anomalies ({r['n_high']:,} High)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Event types in the incident**")
        st.dataframe(pd.DataFrame(r["event_types"]), hide_index=True, use_container_width=True)
    rc = tools.root_causes(ds, iid)
    with right:
        if rc:
            d = pd.DataFrame(rc)
            d["label"] = d["template_id"] + " " + d["name"].str[:38]
            d["where"] = np.where(d["in_incident"], "inside the incident", "outside (earlier in the graph)")
            fig = go.Figure()
            for k, (where, col) in enumerate([("inside the incident", SERIES[0]),
                                              ("outside (earlier in the graph)", SERIES[1])]):
                m = d[d["where"] == where].iloc[::-1]
                fig.add_trace(go.Bar(x=m["score"], y=m["label"], orientation="h", name=where, marker_color=col,
                                     hovertemplate="%{y}<br>PageRank %{x:.4f}<extra></extra>"))
            fig.update_layout(barmode="overlay", xaxis_title="personalized PageRank (higher = more likely origin)")
            st.plotly_chart(_style(fig, 240, "Origin candidates"), use_container_width=True)
        else:
            st.caption("No origin ranking: none of this incident's event types has a kept edge.")
    chain = tools.incident_chain(ds, iid)
    st.markdown("**Event chain** (time order; each link = a kept edge from an event type of the earlier incident to "
                "one of the later incident, start within 60 min). Links *precede and predict*; they are not proof.")
    if chain:
        ch = pd.DataFrame(chain)
        ch["via"] = ch["via_cause"] + " '" + ch["via_cause_name"].str[:30] + "' → " + ch["via_effect"] + " '" \
            + ch["via_effect_name"].str[:30] + "'"
        fnd = _findings(ds)
        refuted = {tuple(x) for x in (fnd or {}).get("refuted", [])}
        ch["skeptic"] = [("✗ refuted" if (a, b) in refuted else "") for a, b in zip(ch["via_cause"], ch["via_effect"])]
        st.dataframe(ch[["src_incident", "dst_incident", "gap_min", "via", "weight", "shared_component", "skeptic"]],
                     hide_index=True, use_container_width=True)
        ids = [e for l in chain for e in l["evidence_ids"]]
    else:
        st.caption("No linked incident within 60 min.")
        ids = []
    _evidence_box(ds, [r["incident_evidence_id"]] + [x["evidence_id"] for x in rc] + ids)


# ======================= Causal graph =======================
def _layout(nodes: list[str], comp: dict) -> dict:
    """Deterministic circle, nodes grouped by component so same-component types sit together."""
    order = sorted(nodes, key=lambda n: (comp.get(n, "~"), n[0], int(n[1:]) if n[1:].isdigit() else 0))
    k = len(order)
    return {n: (math.cos(2 * math.pi * i / k), math.sin(2 * math.pi * i / k)) for i, n in enumerate(order)}


def causal_tab(ds: str):
    if not _ready(ds):
        return
    cs, hk = _art(ds, "causal.json"), _art(ds, "hawkes.json")
    gr = _read(_pq(ds, "causal_edges").as_posix())
    hw = _read(_pq(ds, "hawkes_edges").as_posix())
    gedges = _read(_pq(ds, "graph_edges").as_posix())
    names = _names(ds)
    comp = {r.src: r.dst[2:] for r in gedges[gedges["relation"] == "in_component"].itertuples()}
    st.caption(f"Between the {len(cs['types'])} event types that drive incidents or are most frequent, on "
               f"{cs['fit_steps']:,} train+val steps of {cs['grid_s']} s. An edge A → B means past A improves the "
               "prediction of B beyond B's own past and total log volume: A *precedes and predicts* B.")
    c = st.columns(6)
    c[0].metric("Pairs tested", cs["pairs_tested"])
    c[1].metric("Significant (FDR)", cs["significant_full"])
    c[2].metric("Stable edges", cs["kept_stable"], help="significant in ≥ 70% of 50 bootstraps and strength ≥ 0.02")
    c[3].metric("…PCMCI agrees", cs["kept_and_pcmci"])
    c[4].metric("…confirmed on test", cs["kept_and_test_confirmed"])
    c[5].metric("Hawkes edges", hk["kept_edges"], help=f"half-life {hk['half_life_s']:g} s")

    f1, f2, f3 = st.columns(3)
    show = f1.multiselect("Edges", ["Granger (stable)", "Hawkes (triggers)"], ["Granger (stable)", "Hawkes (triggers)"])
    only_test = f2.toggle("Granger: only test-confirmed", value=False)
    max_edges = f3.slider("Max edges per method", 5, 60, 25)
    fnd = _findings(ds)
    refuted = {tuple(x) for x in (fnd or {}).get("refuted", [])}
    g = gr[gr["kept"] & (gr["confirmed_on_test"] if only_test else True)].head(max_edges)
    h = hw[hw["kept"]].head(max_edges)
    edges = []
    if "Granger (stable)" in show:
        edges += [("granger", r.cause, r.effect, r.strength, f"lag {r.lag_s:g} s · strength {r.strength:.3f} · "
                   f"stable {r.selection:.0%} · test gain {r.test_gain:.3f}") for r in g.itertuples()]
    if "Hawkes (triggers)" in show:
        edges += [("hawkes", r.cause, r.effect, r.share, f"{r.share:.0%} of {r.effect} attributed to {r.cause} · "
                   f"half-life {r.half_life_s:g} s") for r in h.itertuples()]
    nodes = sorted({e[1] for e in edges} | {e[2] for e in edges})
    if not nodes:
        st.info("No edges to show with these filters.")
    else:
        pos = _layout(nodes, comp)
        comps = sorted({comp.get(n, "unknown") for n in nodes}, key=lambda c: (-sum(comp.get(n) == c for n in nodes), c))
        ccol = {c: (SERIES[i] if i < 7 else OTHER) for i, c in enumerate(comps)}      # 8th+ component -> Other
        fig = go.Figure()
        ann = []
        wmax = {m: max([e[3] for e in edges if e[0] == m] or [1]) for m in ["granger", "hawkes"]}
        for m, a, b, w, txt in edges:
            (x0, y0), (x1, y1) = pos[a], pos[b]
            bad = (a, b) in refuted
            col = REFUTED if bad else ("#3a3a3a" if m == "granger" else "#8c8c8c")
            ann.append(dict(x=x1 * 0.92, y=y1 * 0.92, ax=x0 * 0.92, ay=y0 * 0.92, xref="x", yref="y", axref="x",
                            ayref="y", showarrow=True, arrowhead=2, arrowsize=1, arrowcolor=col,
                            arrowwidth=1 + 2.5 * w / wmax[m], opacity=0.85 if m == "granger" else 0.55))
            fig.add_trace(go.Scatter(x=[(x0 + x1) / 2 * 0.92], y=[(y0 + y1) / 2 * 0.92], mode="markers",
                                     marker=dict(size=14, color="rgba(0,0,0,0)"), showlegend=False,
                                     hovertemplate=f"{a} → {b} ({m}{', REFUTED by the Skeptic' if bad else ''})"
                                                   f"<br>{txt}<extra></extra>"))
        for cname in comps:
            ns = [n for n in nodes if comp.get(n, "unknown") == cname]
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=cname[:30],
                text=ns, textposition="middle center", textfont=dict(color="#ffffff", size=10),
                marker=dict(size=34, color=ccol[cname], line=dict(color="#ffffff", width=2)),
                hovertext=[f"{n} '{names.get(n, '')[:60]}' · {cname}" for n in ns], hoverinfo="text"))
        fig.update_layout(annotations=ann, xaxis=dict(visible=False, range=[-1.25, 1.25]),
                          yaxis=dict(visible=False, range=[-1.2, 1.2], scaleanchor="x"))
        st.plotly_chart(_style(fig, 560, "Event types that precede and predict each other (colour = component)"),
                        use_container_width=True)
        st.caption("Dark arrows = Granger (stable), grey = Hawkes (triggers); thicker = stronger. "
                   + (f"Red = refuted by the Skeptic: {', '.join(f'{a} → {b}' for a, b in sorted(refuted))}."
                      if refuted else "No edge refuted by the Skeptic in the last agent run."))

    t1, t2 = st.columns([3, 2])
    with t1:
        st.markdown("**Stable Granger edges**")
        tab = g.assign(cause=g["cause"] + " " + g["cause_name"].str[:28], effect=g["effect"] + " " + g["effect_name"].str[:28])
        st.dataframe(tab[["cause", "effect", "lag_s", "strength", "selection", "pcmci_agrees", "test_gain",
                          "confirmed_on_test"]], hide_index=True, use_container_width=True)
    with t2:
        st.markdown("**Hawkes: where each event type's events come from**")
        pt = pd.DataFrame(hk["per_type"])
        pt["triggered by others"] = (1 - pt["background_share"] - pt["self_share"]).clip(lower=0)
        pt = pt.sort_values("self_share", ascending=False).head(12).iloc[::-1]
        fig = go.Figure()
        for col, label, colour in [("background_share", "background", SERIES[0]), ("self_share", "self-burst", SERIES[1]),
                                   ("triggered by others", "triggered by others", SERIES[2])]:
            fig.add_trace(go.Bar(y=pt["template_id"], x=pt[col], name=label, orientation="h", marker_color=colour,
                                 marker_line=dict(color="#ffffff", width=2),
                                 hovertemplate="%{y}: %{x:.0%} " + label + "<extra></extra>"))
        fig.update_layout(barmode="stack", xaxis=dict(tickformat=".0%", range=[0, 1]))
        st.plotly_chart(_style(fig, 380), use_container_width=True)

    st.markdown("**Ask the Skeptic** (runs the refutation tests now: block shuffle, common driver, time order)")
    pairs = [f"{r.cause} → {r.effect}" for r in gr[gr["kept"]].head(60).itertuples()]
    if pairs:
        pick = st.selectbox("Edge", pairs, key=f"skeptic_pick_{ds}")
        if st.button("Test this edge"):
            a, b = pick.split(" → ")
            res = tools.refute_edge(ds, a, b)
            (st.success if res["passed"] else st.error)(
                f"{a} → {b}: {'survives all tests' if res['passed'] else 'REFUTED'}")
            st.dataframe(pd.DataFrame(res["tests"]), hide_index=True, use_container_width=True)
    if fnd and fnd.get("skeptic"):
        st.markdown("**Skeptic results from the last agent run**")
        sk = pd.DataFrame([{"edge": f"{s['cause']} → {s['effect']}", "verdict": "passed" if s["passed"] else "✗ refuted",
                            "failed tests": ", ".join(t["test"] for t in s["tests"] if not t["passed"])}
                           for s in fnd["skeptic"]])
        st.dataframe(sk, hide_index=True, use_container_width=True)


# ======================= Risk & prediction =======================
def _metrics_table(rows: dict) -> pd.DataFrame:
    d = pd.DataFrame(rows).T
    d.index.name = "method"
    return d[["episodes", "early_recall", "median_lead_min", "false_alarms_day", "alarm_rate", "chance_recall",
              "lift_vs_chance"]].reset_index()


@st.cache_data
def _risk_plot_data(path: str, risk_col: str, level_col: str, bucket: int) -> pd.DataFrame:
    r = pd.read_parquet(path, columns=["step", "start", "split", "fail", risk_col, level_col])
    r["b"] = r["step"] // bucket
    lv = {"High": 3, "Medium": 2, "Low": 1}
    agg = r.groupby("b").agg(start=("start", "first"), split=("split", "first"), risk=(risk_col, "max"),
                             fail=("fail", "max"), level=(level_col, lambda s: max(s, key=lambda x: lv.get(x, 0))))
    return agg


def risk_tab(ds: str):
    if not _ready(ds):
        return
    pred = _art(ds, "prediction.json")
    labelled = ds in LABELLED
    if not labelled:
        st.warning("UNSUPERVISED risk: no labels for this system. Episodes = bursts of High flags from the Day 1 "
                   "detectors; risk = percentile of precursor + CUSUM scores, not a probability.")
    st.caption(f"Failure episodes ({pred['episode_labels']}): {pred['episode_rule']}. Calibration: "
               f"{pred.get('calibration', 'fit on train, calibrate on val')}. Every method is scored per episode next to "
               "persistence (Day 1 High flag) and chance (random alarms at the same rate).")
    hs = [int(h) for h in pred["per_horizon"]]
    rec = int(pred["recommended_horizon_min"])
    c = st.columns([1, 1, 1, 2])
    h = c[0].selectbox("Horizon (min)", hs, index=hs.index(rec), key=f"risk_h_{ds}") if len(hs) > 1 else hs[0]
    c[0].caption(f"recommended: {rec} min ({pred['recommended_by']})")
    risk_col, level_col = (f"p{h}", f"level{h}") if labelled else ("unsup_risk", "unsup_level")
    rp = _pq(ds, "risk")
    last = pd.read_parquet(rp).iloc[-1]
    c[1].metric("Risk at end of log", SEV_ICON.get(last[level_col], last[level_col]))
    c[2].metric("Score", f"{last[risk_col]:.3f}", help=last["risk_kind"])
    ph = pred["per_horizon"][str(h)]
    n_eps = int(max(r["episodes"] for r in ph["test"].values()))
    c[3].metric("Test episodes scored", n_eps)
    if n_eps < 5:
        st.error("Fewer than 5 test episodes: not enough to judge this prediction.")

    n = len(pd.read_parquet(rp, columns=["step"]))
    bucket = max(1, n // 1500)
    pdx = _risk_plot_data(rp.as_posix(), risk_col, level_col, bucket)
    show_split = st.radio("Show", ["test", "all"], horizontal=True, key="risk_split")
    if show_split == "test":
        pdx = pdx[pdx["split"] == "test"]
    fig = go.Figure(go.Scattergl(x=pdx["start"], y=pdx["risk"], mode="lines", name="risk (max per point)",
                                 line=dict(color=SERIES[0], width=2),
                                 hovertemplate="%{x}<br>risk %{y:.3f}<extra></extra>"))
    for lvl in ["High", "Medium"]:
        m = pdx[pdx["level"] == lvl]
        fig.add_trace(go.Scattergl(x=m["start"], y=m["risk"], mode="markers", name=f"alarm {SEV_ICON[lvl]}",
                                   marker=dict(color=SEV_COLOR[lvl], size=8, symbol=SEV_SYMBOL[lvl],
                                               line=dict(color="#fff", width=1.5))))
    f = pdx[pdx["fail"]]
    fig.add_trace(go.Scattergl(x=f["start"], y=[-0.03] * len(f), mode="markers", name="failure episode step",
                               marker=dict(color=INK, size=8, symbol="line-ns-open", line=dict(width=2))))
    fig.update_yaxes(title="probability within horizon" if labelled else "UNSUPERVISED risk percentile",
                     range=[-0.06, 1.02])
    st.plotly_chart(_style(fig, 320, f"Risk over time ({h} min horizon; {bucket} grid step(s) per point)"),
                    use_container_width=True)

    st.markdown(f"#### Early warning per episode – test split, {h} min horizon")
    st.dataframe(_metrics_table(ph["test"]), hide_index=True, use_container_width=True)
    st.caption("lift vs chance = early recall / recall of random alarms at the same alarm rate. Above 1 = better than "
               "chance. persistence = what Day 1 already gave us.")
    if labelled:
        a, b = st.columns(2)
        with a:
            st.markdown("**False alarms vs target** (share of failure-free test steps alarmed)")
            st.dataframe(pd.DataFrame({"target": ph["conformal_target_far"].values(),
                                       "trained once": ph["test_far_frozen"].values(),
                                       "walk-forward": ph["test_far_walk_forward"].values()},
                                      index=["High", "Medium+"]), use_container_width=True)
        with b:
            st.markdown("**Drift** (PSI train vs each test fold; > 0.25 = drifted)")
            st.dataframe(pd.DataFrame(pred.get("drift", [])), hide_index=True, use_container_width=True)
        alarms = pred.get("shap_top_alarms", [])
        if alarms:
            st.markdown("**Why did it alarm?** (SHAP on the near-term hazard)")
            opts = {f"{x['start']} · risk {x['risk']:.3f}": x for x in alarms}
            x = opts[st.selectbox("Alarm", list(opts), key=f"risk_alarm_{ds}")]
            d = pd.DataFrame(x["top_features"]).iloc[::-1]
            fig = go.Figure(go.Bar(x=d["shap"], y=d["feature"], orientation="h", marker_color=SERIES[0],
                                   hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
            st.plotly_chart(_style(fig, 200, "pushes towards failure"), use_container_width=True)

    sig = pd.DataFrame(pred["unsupervised"]["signatures"])
    st.markdown("**Precursor signatures** (event types seen before failure episodes far more often than before "
                f"normal hours; inputs: {pred['unsupervised']['risk_inputs']})")
    if len(sig):
        names = _names(ds)
        sig["name"] = sig["template_id"].map(lambda t: names.get(t, "")[:60])
        st.dataframe(sig[["template_id", "name", "support", "p_pre", "p_normal", "lift"]], hide_index=True,
                     use_container_width=True)
    else:
        st.caption("None: too few training episodes to learn one (a signature needs ≥ 5).")

    major = _art(ds, "prediction_major.json")
    if major:
        st.markdown("#### Target 2a – major failures only")
        hm = str(major["recommended_horizon_min"])
        st.caption(f"{major['episode_rule'].split('; ')[-1]} · episodes " + ", ".join(f"{k} {v}" for k, v in major['episodes_per_split'].items()) + f" · "
                   f"horizon {hm} min (validation choice)")
        st.dataframe(_metrics_table(major["per_horizon"][hm]["test"]), hide_index=True, use_container_width=True)
    block = _art(ds, "block_prediction.json")
    if block:
        st.markdown("#### Target 2b – will this block fail? (predicted from its first N events)")
        st.caption("Early = flagged before the block's first warning/error line. Lead = minutes from the prediction to "
                   "that line (or to the block's end). Labels are REAL.")
        rows = []
        for N, r in block["per_prefix"].items():
            rows.append({"first N events": int(N), "chosen": "✓" if int(N) == block["recommended_prefix"] else "",
                         "val F1": r["val_f1"], "test F1": r["test"]["f1"], "precision": r["test"]["precision"],
                         "× base rate": r["precision_vs_base_rate"], "recall": r["test"]["recall"],
                         "MCC": r["test"]["mcc"], "early recall": r["early"]["early_recall"],
                         "median lead (min)": r["early"]["median_lead_min"],
                         "rule F1 (warning already seen)": r["baseline_prefix_has_warning"]["f1"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ======================= agent findings (Day 2 part) =======================
def findings_day2(ds: str, fnd: dict) -> list[str]:
    ids = []
    if fnd.get("event_chains"):
        st.markdown("#### Event chains (Correlation agent)")
        st.caption("Links precede and predict; every claimed edge was put to the Skeptic's refutation tests.")
        for f in fnd["event_chains"]:
            st.markdown(f"- {f['text']}  \n  <small>evidence: {', '.join(f['evidence_ids'][:6])}"
                        f"{' …' if len(f['evidence_ids']) > 6 else ''}</small>", unsafe_allow_html=True)
            ids += f["evidence_ids"]
        if fnd.get("skeptic"):
            ref = [f"{s['cause']} → {s['effect']}" for s in fnd["skeptic"] if not s["passed"]]
            st.caption(f"Skeptic: {len(fnd['skeptic'])} claims tested, {len(ref)} refuted"
                       + (f" ({', '.join(ref)}) and removed." if ref else "."))
    if fnd.get("risk"):
        st.markdown("#### Risk (Prediction agent)")
        for f in fnd["risk"]:
            st.markdown(f"- {f['text']}  \n  <small>evidence: {', '.join(f['evidence_ids'])}</small>",
                        unsafe_allow_html=True)
            ids += f["evidence_ids"]
    return ids
