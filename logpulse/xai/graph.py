"""A2 Knowledge graph per dataset + incident links + root causes (design v2 §4.1).

One shared memory for the Day 2 agents: Correlation writes it (through this pipeline step), Prediction and the
3b Advisor read it. Written by the pipeline only (single-writer rule).

  graph_nodes.parquet  node_id, kind (event_type | component | incident), label
  graph_edges.parquet  src, dst, relation, weight, lag_s, method, confidence, evidence_id
      relation: precedes_predicts (Granger, kept) | excites (Hawkes, kept) | in_component | part_of | precursor_of
  incident_links.parquet  incident X -> later incident Y (start within LINK_WINDOW_MIN) when a kept edge goes from an
      event type of X to an event type of Y. shared_component is reported, not required: cross-component propagation
      (HDFS NameNode -> DataNode) is exactly what we want to see.
  rootcause.parquet    incident_id, rank, template_id, score (personalized PageRank, rootcause.py)
  evidence_d2.parquet  evidence for all of the above (same EV- id format as Day 1, so the validator can check it)
"""
import json

import pandas as pd

from logpulse.common.config import LABELLED, artifacts, processed
from logpulse.common.ids import evidence_id
from logpulse.ingest.store import query, read_table
from logpulse.xai.rootcause import edge_weights, rank_incident

LINK_WINDOW_MIN = 60
MAX_RANKED_INCIDENTS = 300      # root causes for the biggest incidents (by anomaly count) + every test incident


def r_eps(rows: dict) -> str:
    n = {r["episodes"] for r in rows.values()}
    return f"{int(max(n))} episodes" if n else "0 episodes"


def dominant_component(dataset: str, types: list[str]) -> dict:
    p = (processed(dataset) / "events.parquet").as_posix()
    df = query(f"""SELECT template_id, component, count(*) AS n FROM read_parquet('{p}')
                   WHERE template_id IN (SELECT unnest(?)) GROUP BY ALL""", [types])
    df = df.sort_values(["template_id", "n", "component"], ascending=[True, False, True])
    return df.drop_duplicates("template_id").set_index("template_id")["component"].to_dict()


def build_graph(dataset: str) -> dict:
    out = processed(dataset)
    inc = read_table(dataset, "incidents")
    gr = read_table(dataset, "causal_edges")
    hk = read_table(dataset, "hawkes_edges")
    tpl = read_table(dataset, "templates", columns=["template_id", "name"]).set_index("template_id")["name"]
    ev_rows, edges = [], []

    def ev(anchor, kind, ref, summary):
        eid = evidence_id(dataset, anchor, kind, ref)
        ev_rows.append({"evidence_id": eid, "kind": kind, "ref": ref, "summary": summary})
        return eid

    for r in gr[gr["kept"]].itertuples():
        eid = ev("graph", "causal_edge", f"causal_edges.parquet:cause={r.cause}:effect={r.effect}",
                 f"{r.cause} '{r.cause_name}' precedes and predicts {r.effect} '{r.effect_name}': lag {r.lag_s} s, "
                 f"strength {r.strength:.3f}, stable in {r.selection:.0%} of bootstraps, PCMCI "
                 f"{'agrees' if r.pcmci_agrees == True else 'does not agree'}, test gain {r.test_gain:.3f}")
        edges.append({"src": r.cause, "dst": r.effect, "relation": "precedes_predicts", "weight": r.strength,
                      "lag_s": r.lag_s, "method": "granger", "confidence": r.selection, "evidence_id": eid})
    for r in hk[hk["kept"]].itertuples():
        eid = ev("graph", "excitation", f"hawkes_edges.parquet:cause={r.cause}:effect={r.effect}",
                 f"{r.cause} '{r.cause_name}' excites {r.effect} '{r.effect_name}': {r.share:.0%} of {r.effect} "
                 f"events attributed to {r.cause}, {r.alpha:.3f} extra per event, half-life {r.half_life_s:g} s")
        edges.append({"src": r.cause, "dst": r.effect, "relation": "excites", "weight": r.share,
                      "lag_s": r.half_life_s, "method": "hawkes", "confidence": None, "evidence_id": eid})

    types = sorted(set(gr["cause"]) | set(gr["effect"]) | {t for ts in inc["top_event_types"] for t in ts})
    comp = dominant_component(dataset, types)
    for t, c in comp.items():
        edges.append({"src": t, "dst": f"C:{c}", "relation": "in_component", "weight": 1.0, "lag_s": None,
                      "method": "events", "confidence": None, "evidence_id": None})

    W = edge_weights(gr, hk)
    kept_pairs = W.set_index(["cause", "effect"])["w"].to_dict()
    inc = inc.sort_values(["start", "incident_id"]).reset_index(drop=True)
    inc_ev = {}
    for r in inc.itertuples():
        inc_ev[r.incident_id] = ev(r.incident_id, "incident", f"incidents.parquet:incident_id={r.incident_id}",
                                   f"{r.kind} {r.start} -> {r.end} ({r.duration_min:g} min): {r.n_anomalies} "
                                   f"High/Medium anomalies ({r.n_high} High), event types {', '.join(r.top_event_types)}")
        for t in r.top_event_types:
            edges.append({"src": t, "dst": r.incident_id, "relation": "part_of", "weight": 1.0, "lag_s": None,
                          "method": "incidents", "confidence": None, "evidence_id": inc_ev[r.incident_id]})

    # ---- incident links ----
    links = []
    starts = inc["start"].to_numpy()
    for x in inc.itertuples():
        later = inc[(inc["start"] > x.start) & (inc["start"] <= x.start + pd.Timedelta(minutes=LINK_WINDOW_MIN))]
        for y in later.itertuples():
            cand = [(kept_pairs[(a, b)], a, b) for a in x.top_event_types for b in y.top_event_types
                    if a != b and (a, b) in kept_pairs]
            if not cand:
                continue
            w, a, b = max(cand)
            gap = (y.start - x.start).total_seconds() / 60
            eid = ev(x.incident_id, "incident_link", f"incident_links:{x.incident_id}->{y.incident_id}:via={a}->{b}",
                     f"incident {x.incident_id} ({x.start}) precedes {y.incident_id} ({y.start}) by {gap:g} min "
                     f"via {a} '{tpl.get(a, '')}' -> {b} '{tpl.get(b, '')}' (edge weight {w:.3f})")
            links.append({"src_incident": x.incident_id, "dst_incident": y.incident_id, "via_cause": a, "via_effect": b,
                          "weight": round(w, 4), "gap_min": round(gap, 1),
                          "shared_component": comp.get(a) is not None and comp.get(a) == comp.get(b),
                          "evidence_ids": [inc_ev[x.incident_id], inc_ev[y.incident_id], eid]})
    links = pd.DataFrame(links, columns=["src_incident", "dst_incident", "via_cause", "via_effect", "weight",
                                         "gap_min", "shared_component", "evidence_ids"])

    # ---- root causes ----
    big = inc.sort_values(["n_anomalies", "incident_id"], ascending=[False, True]).head(MAX_RANKED_INCIDENTS)
    ranked = pd.concat([big, inc[inc["split"] == "test"]]).drop_duplicates("incident_id")
    rc = []
    for r in ranked.itertuples():
        for k, c in enumerate(rank_incident(W, list(r.top_event_types)), start=1):
            eid = ev(r.incident_id, "root_cause", f"rootcause.parquet:incident_id={r.incident_id}:rank={k}",
                     f"origin candidate {k} for {r.incident_id}: {c['template_id']} '{tpl.get(c['template_id'], '')}' "
                     f"(PageRank {c['score']:.3f}, {'inside' if c['in_incident'] else 'outside'} the incident)")
            rc.append({"incident_id": r.incident_id, "rank": k, **c, "evidence_id": eid})
    rc = pd.DataFrame(rc, columns=["incident_id", "rank", "template_id", "score", "in_incident", "evidence_id"])

    # ---- prediction evidence (P1-P4; written by detect/predict.py, run before this step) ----
    pred_path = artifacts(dataset) / "prediction.json"
    if pred_path.exists():
        pred = json.loads(pred_path.read_text())
        for hm, v in pred["per_horizon"].items():
            for part in ["val", "test"]:
                # labelled val = one metrics dict for the hazard model; otherwise {method: metrics}
                rows = {"hazard (frozen)": v[part]} if part == "val" and dataset in LABELLED else v[part]
                txt = "; ".join(f"{m}: early recall {r['early_recall']}, lead {r['median_lead_min']} min, "
                                f"{r['false_alarms_day']} false alarms/day, lift vs chance {r['lift_vs_chance']}"
                                for m, r in rows.items())
                ev("prediction", "prediction", f"prediction.json:horizon={hm}:split={part}",
                   f"{hm} min horizon, {part} split, {pred['episode_labels']} episodes ({r_eps(rows)}): {txt}")
            if "test_far_frozen" in v:
                ev("prediction", "prediction", f"prediction.json:horizon={hm}:false_alarm_rate",
                   f"{hm} min: conformal target High 0.01 / Medium 0.05 of failure-free steps; test frozen "
                   f"{v['test_far_frozen']}, walk-forward {v['test_far_walk_forward']}")
        if pred.get("drift"):
            ev("prediction", "drift", "prediction.json:drift",
               "; ".join(f"fold {d['fold']} from {d['start']}: {d['share_drifted']:.0%} of features drifted "
                         f"(PSI > 0.25), top {', '.join(d['top_drifted'])}" for d in pred["drift"]))
        risk = read_table(dataset, "risk")
        last = risk.iloc[-1]
        ev("prediction", "risk_step", "risk.parquet:step=last",
           f"risk at the end of the log ({last['start']}): {last['risk']:.4f} ({last['level']}), {last['risk_kind']}")
        for a in pred.get("shap_top_alarms", []):
            ev("prediction", "risk_step", f"risk.parquet:step={a['step']}",
               f"alarm at {a['start']}: risk {a['risk']:.4f}; top SHAP drivers "
               + ", ".join(f"{f['feature']} ({f['shap']:+.4f})" for f in a["top_features"]))
        for s in pred["unsupervised"]["signatures"]:
            eid = ev("prediction", "precursor", f"precursors.parquet:template_id={s['template_id']}",
                     f"precursor {s['template_id']} '{tpl.get(s['template_id'], '')}': present before "
                     f"{s['support']} episodes (p {s['p_pre']}) vs {s['p_normal']} of normal hours, lift {s['lift']}")
            edges.append({"src": s["template_id"], "dst": "failure", "relation": "precursor_of", "weight": s["lift"],
                          "lag_s": None, "method": "precursors", "confidence": None, "evidence_id": eid})

    major_path = artifacts(dataset) / "prediction_major.json"
    if major_path.exists():
        mj = json.loads(major_path.read_text())
        for hm, v in mj["per_horizon"].items():
            rows = v["test"]
            ev("prediction", "prediction", f"prediction_major.json:horizon={hm}:split=test",
               f"MAJOR failures only ({mj['episode_rule'].split('; ')[-1]}), {hm} min horizon, test split "
               f"({r_eps(rows)}): " + "; ".join(
                   f"{m}: early recall {r['early_recall']}, lead {r['median_lead_min']} min, "
                   f"{r['false_alarms_day']} false alarms/day, lift vs chance {r['lift_vs_chance']}" for m, r in rows.items()))
    block_path = artifacts(dataset) / "block_prediction.json"
    if block_path.exists():
        bp = json.loads(block_path.read_text())
        for N, r in bp["per_prefix"].items():
            e = r["early"]
            ev("prediction", "prediction", f"block_prediction.json:N={N}",
               f"block failure from its first {N} events, test split ({r['eligible_blocks']['test']} blocks, "
               f"{r['anomalous_test']} anomalous, base rate {r['test_base_rate']}): F1 {r['test']['f1']}, precision "
               f"{r['test']['precision']} ({r['precision_vs_base_rate']}x base rate), recall {r['test']['recall']}, "
               f"MCC {r['test']['mcc']}, PR-AUC {r['test']['pr_auc']}; caught before any warning/error line: "
               f"{e['caught_before_any_warning']} of {e['anomalous_without_warning_in_prefix']} (early recall "
               f"{e['early_recall']}), median lead {e['median_lead_min']} min; rule 'prefix has a warning' F1 "
               f"{r['baseline_prefix_has_warning']['f1']}")

    # ---- nodes ----
    nodes = [{"node_id": t, "kind": "event_type", "label": tpl.get(t, "")} for t in types]
    nodes += [{"node_id": f"C:{c}", "kind": "component", "label": c} for c in sorted(set(comp.values()))]
    nodes += [{"node_id": r.incident_id, "kind": "incident", "label": f"{r.kind} {r.start}"} for r in inc.itertuples()]

    pd.DataFrame(nodes).to_parquet(out / "graph_nodes.parquet", index=False)
    pd.DataFrame(edges).to_parquet(out / "graph_edges.parquet", index=False)
    links.to_parquet(out / "incident_links.parquet", index=False)
    rc.to_parquet(out / "rootcause.parquet", index=False)
    pd.DataFrame(ev_rows).drop_duplicates("evidence_id").to_parquet(out / "evidence_d2.parquet", index=False)
    summary = {"nodes": len(nodes), "edges": len(edges), "incident_links": len(links),
               "links_shared_component": int(links["shared_component"].sum()),
               "incidents_ranked": int(rc["incident_id"].nunique()), "evidence_items": len(ev_rows)}
    print(f"[{dataset}] graph: {summary}")
    return summary
