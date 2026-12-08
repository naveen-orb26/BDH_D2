"""Read-only tools the agents call. Every tool takes `dataset=` and loads only that dataset's bundle.
Tools compute; agents decide. Nothing here writes Parquet."""
import json
import re

import pandas as pd

from logpulse.common.config import LABELLED, SAMPLES_DIR, artifacts, check_dataset, processed, raw
from logpulse.common.schema import (Anomaly, AnomalyReport, Counterfactual, CounterfactualStep, Evidence,
                                    ShapItem)
from logpulse.detect import registry
from logpulse.ingest.store import get_raw_lines as _raw_lines


def _p(dataset: str, name: str):
    return processed(check_dataset(dataset)) / name


def outputs_ready(dataset: str) -> dict:
    names = ["events.parquet", "templates.parquet", "profile.json", "units.parquet", "counts.parquet",
             "anomalies.parquet", "evidence.parquet", "evaluation.json"]
    return {n: _p(dataset, n).exists() for n in names}


def profile(dataset: str) -> dict:
    return json.loads(_p(dataset, "profile.json").read_text())


def detector_registry(dataset: str) -> dict:
    return {n: registry.DETECTORS[n].DESCRIPTION for n in registry.available(dataset in LABELLED)}


def thresholds(dataset: str) -> dict:
    return json.loads((artifacts(dataset) / "thresholds.json").read_text())


def evaluation(dataset: str) -> dict:
    return json.loads(_p(dataset, "evaluation.json").read_text())


def get_anomalies(dataset: str, top_k: int = 20, split: str | None = None, severity: str | None = None) -> pd.DataFrame:
    top_k = min(int(top_k), 20)                    # limit from the architecture: top-K <= 20
    an = pd.read_parquet(_p(dataset, "anomalies.parquet"))
    units = pd.read_parquet(_p(dataset, "units.parquet"), columns=["unit_id", "split", "label"])
    an = an.merge(units, on="unit_id", how="left")
    if split:
        an = an[an["split"] == split]
    if severity:
        an = an[an["severity"] == severity]
    return an.head(top_k)


def all_evidence(dataset: str) -> pd.DataFrame:
    """Day 1 evidence + Day 2 evidence (evidence_d2.parquet, written by xai/graph.py)."""
    parts = [pd.read_parquet(_p(dataset, "evidence.parquet"))]
    if _p(dataset, "evidence_d2.parquet").exists():
        parts.append(pd.read_parquet(_p(dataset, "evidence_d2.parquet")))
    return pd.concat(parts, ignore_index=True)


def get_evidence(dataset: str, evidence_id: str) -> dict | None:
    ev = all_evidence(dataset)
    row = ev[ev["evidence_id"] == evidence_id]
    return None if row.empty else row.iloc[0].to_dict()


def get_raw_lines(dataset: str, evidence_id: str, limit: int = 10) -> list[dict]:
    """Raw log lines behind a log_lines evidence item."""
    ev = get_evidence(dataset, evidence_id)
    if not ev or ev["kind"] != "log_lines":
        return []
    file, nums = ev["ref"].split(":lines=")
    nums = [int(x) for x in nums.split(",")][:limit]
    text = _raw_lines(dataset, file, nums)
    return [{"file": file, "line_no": n, "text": text.get(n, "")} for n in nums]


def compare_to_baseline(dataset: str, unit_id: str) -> dict:
    u = pd.read_parquet(_p(dataset, "units.parquet"))
    u = u[u["unit_id"] == unit_id].iloc[0]
    base = json.loads((artifacts(dataset) / "chunking.json").read_text())["baseline"]
    return {"unit_id": unit_id, "split": u["split"], "n_lines": int(u["n_lines"]), "n_error": int(u["n_error"]),
            "n_warn": int(u["n_warn"]), "n_new_templates": int(u["n_new_templates"]),
            "train_median_lines": base["n_lines"]["median"], "train_median_errors": base["n_error"]["median"],
            "label": None if pd.isna(u["label"]) else int(u["label"])}


def recompute_stat(dataset: str, unit_id: str, metric: str) -> float:
    """Critic tool: recompute a unit metric straight from units.parquet."""
    u = pd.read_parquet(_p(dataset, "units.parquet"))
    return float(u.loc[u["unit_id"] == unit_id, metric].iloc[0])


def explain_shap(dataset: str, anomaly_id: str, model: str | None = None) -> list[dict]:
    path = _p(dataset, "shap.parquet")
    if not path.exists():
        return []
    s = pd.read_parquet(path)
    s = s[s["anomaly_id"] == anomaly_id]
    if model:
        s = s[s["model"] == model]
    tpl = pd.read_parquet(_p(dataset, "templates.parquet"), columns=["template_id", "text", "name"])
    return s.merge(tpl, on="template_id", how="left").to_dict("records")


def counterfactual(dataset: str, anomaly_id: str) -> dict | None:
    path = _p(dataset, "counterfactual.parquet")
    if not path.exists():
        return None
    c = pd.read_parquet(path)
    c = c[c["anomaly_id"] == anomaly_id]
    if c.empty:
        return None
    r = c.iloc[0].to_dict()
    r["steps"] = json.loads(r["steps"])
    return r


def get_anomaly_report(dataset: str, anomaly_id: str) -> AnomalyReport:
    an = pd.read_parquet(_p(dataset, "anomalies.parquet"))
    a = an[an["anomaly_id"] == anomaly_id].iloc[0]
    ev = pd.read_parquet(_p(dataset, "evidence.parquet")).set_index("evidence_id")
    units = pd.read_parquet(_p(dataset, "units.parquet"), columns=["unit_id", "split", "label"]).set_index("unit_id")
    evidence = [Evidence(evidence_id=e, **ev.loc[e][["kind", "ref", "summary"]].to_dict()) for e in a["evidence_ids"]
                if e in ev.index]
    sh = explain_shap(dataset, anomaly_id)
    model = "D5" if any(x["model"] == "D5" for x in sh) else (sh[0]["model"] if sh else None)
    shap_items = [ShapItem(template_id=x["template_id"], template_text=x["text"] or "", value=x["value"],
                           count=x["count"]) for x in sh if x["model"] == model]
    cf = counterfactual(dataset, anomaly_id)
    cf_obj = None
    if cf:
        cf_obj = Counterfactual(steps=[CounterfactualStep(**s) for s in cf["steps"]], score_before=cf["score_before"],
                                score_after=cf["score_after"], threshold=cf["threshold"],
                                reached_normal=cf["reached_normal"])
    lab = units.at[a["unit_id"], "label"]
    return AnomalyReport(
        dataset=dataset,
        anomaly=Anomaly(anomaly_id=a["anomaly_id"], unit_id=a["unit_id"], start=str(a["start"]), end=str(a["end"]),
                        detectors=list(a["detectors"]), score=float(a["score"]), severity=a["severity"],
                        reason=a["reason"], evidence_ids=list(a["evidence_ids"])),
        evidence=evidence, shap_top_k=shap_items, counterfactual=cf_obj,
        split=units.at[a["unit_id"], "split"], label=None if pd.isna(lab) else int(lab))


# ---- Parser agent tools ----
def sample_lines(dataset: str, n: int = 20) -> list[str]:
    from logpulse.ingest.adapters import get_adapter
    path = raw(dataset) / get_adapter(dataset).RAW_FILE
    if not path.exists():
        path = SAMPLES_DIR / dataset / get_adapter(dataset).SAMPLE_FILE
    out = []
    with open(path, "rb") as f:
        for line in f:
            out.append(line.decode("utf-8", "replace").rstrip("\r\n"))
            if len(out) >= n:
                break
    return out


def test_layout(dataset: str, pattern: str, n: int = 2000) -> float:
    """Share of sample lines a proposed header regex parses (must be >= 0.99 to be accepted)."""
    lines = sample_lines(dataset, n)
    rx = re.compile(pattern)
    return sum(1 for x in lines if rx.match(x)) / max(len(lines), 1)


# ---- Day 2: Correlation agent tools (design v2 §4.1). Read-only. ----
def _names(dataset: str) -> pd.Series:
    return pd.read_parquet(_p(dataset, "templates.parquet"), columns=["template_id", "name"]).set_index("template_id")["name"]


def _ev_id(dataset: str, ref: str) -> str | None:
    ev = pd.read_parquet(_p(dataset, "evidence_d2.parquet"), columns=["evidence_id", "ref"])
    row = ev[ev["ref"] == ref]
    return None if row.empty else row["evidence_id"].iloc[0]


def list_incidents(dataset: str, top_k: int = 20, split: str | None = None) -> pd.DataFrame:
    """Biggest incidents first (n_anomalies, then High count). top_k <= 20."""
    inc = pd.read_parquet(_p(dataset, "incidents.parquet"))
    links = pd.read_parquet(_p(dataset, "incident_links.parquet"))
    linked = set(links["src_incident"]) | set(links["dst_incident"])
    inc["linked"] = inc["incident_id"].isin(linked)
    if split:
        inc = inc[inc["split"] == split]
    inc = inc.sort_values(["n_anomalies", "n_high", "incident_id"], ascending=[False, False, True])
    return inc.head(min(int(top_k), 20))


def get_incident(dataset: str, incident_id: str) -> dict | None:
    inc = pd.read_parquet(_p(dataset, "incidents.parquet"))
    row = inc[inc["incident_id"] == incident_id]
    if row.empty:
        return None
    r = row.iloc[0].to_dict()
    names = _names(dataset)
    r["event_types"] = [{"template_id": t, "name": names.get(t, "")} for t in r["top_event_types"]]
    r["incident_evidence_id"] = _ev_id(dataset, f"incidents.parquet:incident_id={incident_id}")
    return r


def incident_chain(dataset: str, incident_id: str, depth: int = 3) -> list[dict]:
    """Strongest link into and out of the incident, followed up to `depth` steps each way (time ordered)."""
    links = pd.read_parquet(_p(dataset, "incident_links.parquet"))
    if links.empty:
        return []
    back, fwd = [], []
    cur = incident_id
    for _ in range(depth):
        l = links[links["dst_incident"] == cur].sort_values(["weight", "src_incident"], ascending=[False, True])
        if l.empty:
            break
        back.insert(0, l.iloc[0].to_dict())
        cur = l.iloc[0]["src_incident"]
    cur = incident_id
    for _ in range(depth):
        l = links[links["src_incident"] == cur].sort_values(["weight", "dst_incident"], ascending=[False, True])
        if l.empty:
            break
        fwd.append(l.iloc[0].to_dict())
        cur = l.iloc[0]["dst_incident"]
    names = _names(dataset)
    out = []
    for l in back + fwd:
        l["via_cause_name"], l["via_effect_name"] = names.get(l["via_cause"], ""), names.get(l["via_effect"], "")
        l["evidence_ids"] = list(l["evidence_ids"])
        out.append(l)
    return out


def root_causes(dataset: str, incident_id: str) -> list[dict]:
    rc = pd.read_parquet(_p(dataset, "rootcause.parquet"))
    rc = rc[rc["incident_id"] == incident_id].sort_values("rank")
    names = _names(dataset)
    return [{**r, "name": names.get(r["template_id"], "")} for r in rc.to_dict("records")]


def causal_edges(dataset: str, top_k: int = 10, confirmed_only: bool = True) -> list[dict]:
    """Kept Granger edges, strongest first; with evidence ids."""
    ed = pd.read_parquet(_p(dataset, "causal_edges.parquet"))
    ed = ed[ed["kept"] & (ed["confirmed_on_test"] if confirmed_only else True)]
    ed = ed.sort_values(["strength", "cause", "effect"], ascending=[False, True, True]).head(top_k)
    out = []
    for r in ed.to_dict("records"):
        r["evidence_id"] = _ev_id(dataset, f"causal_edges.parquet:cause={r['cause']}:effect={r['effect']}")
        r["pcmci_agrees"] = None if pd.isna(r["pcmci_agrees"]) else bool(r["pcmci_agrees"])
        out.append(r)
    return out


def edge_evidence(dataset: str, cause: str, effect: str) -> list[str]:
    ids = [_ev_id(dataset, f"causal_edges.parquet:cause={cause}:effect={effect}"),
           _ev_id(dataset, f"hawkes_edges.parquet:cause={cause}:effect={effect}")]
    return [i for i in ids if i]


def correlation_summary(dataset: str) -> dict:
    c = json.loads((artifacts(dataset) / "causal.json").read_text())
    h = json.loads((artifacts(dataset) / "hawkes.json").read_text())
    return {k: c[k] for k in ["grid_s", "fit_steps", "test_steps", "pairs_tested", "significant_full", "kept_stable",
                              "kept_and_pcmci", "kept_and_test_confirmed", "pcmci"]} | {
        "hawkes_half_life_s": h["half_life_s"], "hawkes_edges": h["kept_edges"]}


# ---- Day 2: Skeptic Critic refutation tools (A1) ----
def refute_edge(dataset: str, cause: str, effect: str) -> dict:
    """Block-shuffle test + common-driver test + time order. passed = the claim survives all three."""
    from logpulse.xai.causal import block_shuffle_test, common_driver_test
    ed = pd.read_parquet(_p(dataset, "causal_edges.parquet"))
    row = ed[(ed["cause"] == cause) & (ed["effect"] == effect)]
    if row.empty:                                 # not a Granger pair (e.g. Hawkes-only): time order from Hawkes lag
        return {"cause": cause, "effect": effect, "passed": True, "tests": [], "note": "not a tested Granger pair"}
    sh = block_shuffle_test(dataset, cause, effect)
    cd = common_driver_test(dataset, cause, effect)
    order = {"test": "time_order", "lag_s": float(row["lag_s"].iloc[0]), "passed": float(row["lag_s"].iloc[0]) > 0}
    return {"cause": cause, "effect": effect, "tests": [sh, cd, order],
            "passed": sh["passed"] and cd["passed"] and order["passed"]}


# ---- Day 2: Prediction agent tools ----
def prediction_summary(dataset: str) -> dict:
    return json.loads((artifacts(dataset) / "prediction.json").read_text())


def risk_at(dataset: str, step: int | None = None) -> dict:
    """Risk row at a step (default: the last step of the log)."""
    r = pd.read_parquet(_p(dataset, "risk.parquet"))
    row = r.iloc[-1] if step is None else r[r["step"] == step].iloc[0]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
