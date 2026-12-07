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


def get_evidence(dataset: str, evidence_id: str) -> dict | None:
    ev = pd.read_parquet(_p(dataset, "evidence.parquet"))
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
