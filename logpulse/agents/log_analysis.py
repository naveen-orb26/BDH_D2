"""Log Analysis agent (tools compute facts; LLM or rules draft findings).

1. read the profile and the detector registry (configs only from the registry)
2. pick the top-K anomalies (K <= 20), held-out test split first, and investigate each with at most 8 tool calls
   (report, baseline comparison, raw lines, SHAP, counterfactual)
3. build the FACTS JSON (every number agents may use) + early signals + affected components + evaluation
4. draft findings with evidence IDs: LLM writes the text from the facts if available, else rules templates.
On "revise" from the Critic, findings with problems are replaced by their rules version.
"""
import json
import time

import pandas as pd
from pydantic import BaseModel, Field

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.common.config import LABELLED, artifacts, processed
from logpulse.ingest.store import connect

TOP_K = 10
LOOKBACK_MIN = 60
MAX_CALLS_PER_ANOMALY = 8


class DraftFindingItem(BaseModel):
    anomaly_id: str | None = None
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class DraftFindingsOutput(BaseModel):
    top_anomalies: list[DraftFindingItem] = Field(default_factory=list)
    early_signals: list[DraftFindingItem] = Field(default_factory=list)


def fmt(x) -> str:
    x = float(x)
    return f"{x:.1f}" if abs(x - round(x)) > 1e-9 else f"{int(round(x))}"


# ---------------- facts ----------------
def investigate(ds: str, a: pd.Series, calls: list) -> dict:
    """At most MAX_CALLS_PER_ANOMALY tool calls for one anomaly."""
    n = 0

    def call(name, fn, *args):
        nonlocal n
        if n >= MAX_CALLS_PER_ANOMALY:
            return None
        n += 1
        calls.append(name)
        return fn(*args)

    rep = call("get_anomaly_report", tools.get_anomaly_report, ds, a["anomaly_id"])
    base = call("compare_to_baseline", tools.compare_to_baseline, ds, a["unit_id"])
    ev = {e.kind: e for e in rep.evidence}
    raw = call("get_raw_lines", tools.get_raw_lines, ds, ev["log_lines"].evidence_id, 3) if "log_lines" in ev else []
    return {
        "anomaly_id": rep.anomaly.anomaly_id, "unit_id": rep.anomaly.unit_id, "split": rep.split, "label": rep.label,
        "start": rep.anomaly.start, "end": rep.anomaly.end, "severity": rep.anomaly.severity,
        "score": rep.anomaly.score, "detectors": rep.anomaly.detectors, "reason": rep.anomaly.reason,
        "baseline": base,
        "evidence": {k: {"evidence_id": e.evidence_id, "summary": e.summary} for k, e in ev.items()},
        "shap_top": [{"template_id": s.template_id, "value": round(s.value, 3), "count": s.count,
                      "text": s.template_text[:80]} for s in rep.shap_top_k[:3]],
        "counterfactual": rep.counterfactual.model_dump() if rep.counterfactual else None,
        "raw_lines_sample": [r["text"][:200] for r in raw],
        "evidence_ids": rep.anomaly.evidence_ids, "tool_calls": n,
    }


def early_signals(ds: str, an: pd.DataFrame, units: pd.DataFrame) -> dict:
    """Labelled windows: flags on normal windows in the LOOKBACK_MIN before a labelled burst (test split).
    Unlabelled: lower-severity flags in the LOOKBACK_MIN before a High flag."""
    if units["unit_type"].iloc[0] == "session":
        return {"mode": "not computed for session units (HDFS sessions are not a time series)", "signals": []}
    look = pd.Timedelta(minutes=LOOKBACK_MIN)
    width = (units["end"] - units["start"]).iloc[0]
    an = an.merge(units[["unit_id", "split", "label"]], on="unit_id", how="left").sort_values("start")
    if ds in LABELLED:          # target = labelled anomalous test windows; warning = a flag on a normal test window
        targets = units[(units["split"] == "test") & (units["label"] == 1)].sort_values("start")
        warn = an[(an["label"] == 0) & (an["split"] == "test")]
        mode = f"labelled: a flag on a NORMAL test window within {LOOKBACK_MIN} min before a labelled anomalous burst"
    else:                       # target = High flags; warning = a Medium/Low flag
        targets = an[an["severity"] == "High"]
        warn = an[an["severity"] != "High"]
        mode = f"unlabelled: a Medium/Low flag within {LOOKBACK_MIN} min before a burst of High flags (no labels)"
    # consecutive target windows form one burst; keep the burst's first window
    gap = targets["start"].diff()
    bursts = targets[gap.isna() | (gap > width)]
    sig, used = [], set()
    for b in bursts.itertuples():
        prior = warn[(warn["start"] < b.start) & (warn["start"] >= b.start - look) & ~warn["unit_id"].isin(used)]
        if len(prior):
            f = prior.iloc[0]                       # earliest warning = longest lead
            used.add(f["unit_id"])
            sig.append({"anomaly_id": f["anomaly_id"], "flag_unit": f["unit_id"], "burst_unit": b.unit_id,
                        "lead_minutes": round((b.start - f["start"]).total_seconds() / 60, 1),
                        "evidence_ids": list(f["evidence_ids"])[:3]})
    # chance baseline: how often does ANY other window have a warning flag in the 60 min before it?
    others = units[~units["unit_id"].isin(targets["unit_id"])]
    if ds in LABELLED:
        others = others[others["split"] == "test"]
    w = warn["start"].sort_values().to_numpy()
    s = others["start"].to_numpy()
    has_prior = (pd.Series(w.searchsorted(s, side="left")) - pd.Series(w.searchsorted(s - look, side="left"))) > 0
    out = {"mode": mode, "bursts": int(len(bursts)), "bursts_with_early_flag": len(sig),
           "early_flag_rate": round(len(sig) / max(len(bursts), 1), 3),
           "chance_rate": round(float(has_prior.mean()), 3) if len(s) else None,
           "chance_rule": f"share of other windows that also have a warning flag in the {LOOKBACK_MIN} min before them"}
    sig = sorted(sig, key=lambda s: -s["lead_minutes"])
    out["median_lead_minutes"] = float(pd.Series([s["lead_minutes"] for s in sig]).median()) if sig else None
    out["signals"] = sig[:5]
    return out


def affected_components(ds: str, top: list[dict]) -> list[dict]:
    """Components of the raw evidence lines of the top anomalies."""
    nums = []
    for t in top:
        ev = t["evidence"].get("log_lines")
        if ev:
            e = tools.get_evidence(ds, ev["evidence_id"])
            nums += [int(x) for x in e["ref"].split(":lines=")[1].split(",")]
    if not nums:
        return []
    con = connect()
    p = (processed(ds) / "events.parquet").as_posix()
    df = con.execute(f"SELECT component, count(*) AS evidence_lines FROM read_parquet('{p}') "
                     f"WHERE line_no IN ({','.join(map(str, nums))}) GROUP BY 1 ORDER BY 2 DESC LIMIT 5").df()
    con.close()
    return df.to_dict("records")


def eval_summary(ds: str) -> dict:
    e = tools.evaluation(ds)
    out = {}
    for key in ["labelled", "pseudo"]:
        if key in e:
            out[key] = {"mode": e[key]["mode"], "test_units": e[key]["test_units"],
                        "detectors": {d: {k: m[k] for k in ["precision", "recall", "f1", "mcc"]}
                                      for d, m in e[key]["detectors"].items()}}
    s = e["synthetic"]
    out["synthetic"] = {"mode": s["mode"], "per_kind_n": s["per_kind_n"], "clean_flag_rate": s["clean_flag_rate"],
                        "detection_rate": {k: v["vote_any_unsupervised"] for k, v in s["detection_rate"].items()}}
    return out


def build_facts(ds: str, trace: list) -> dict:
    prof = tools.profile(ds)
    dets = tools.detector_registry(ds)
    thr = tools.thresholds(ds)
    trace.append(event("log_analysis", "tool:profile+registry", detectors=list(dets)))
    an = pd.read_parquet(processed(ds) / "anomalies.parquet")
    units = pd.read_parquet(processed(ds) / "units.parquet")
    # held-out period first (test split), then fill up from the other splits
    top_df = tools.get_anomalies(ds, top_k=TOP_K, split="test")
    if len(top_df) < TOP_K:
        rest = tools.get_anomalies(ds, top_k=20)
        top_df = pd.concat([top_df, rest[~rest["anomaly_id"].isin(top_df["anomaly_id"])]]).head(TOP_K)
    top = []
    for _, a in top_df.iterrows():
        calls = []
        top.append(investigate(ds, a, calls))
        trace.append(event("log_analysis", "investigate", anomaly_id=a["anomaly_id"], tool_calls=calls))
    sp = an.merge(units[["unit_id", "split"]], on="unit_id")
    facts = {
        "dataset": ds,
        "profile": {k: prof[k] for k in ["lines_parsed", "unparsed_rate", "time_start", "time_end", "span_days",
                                         "components", "templates", "templates_new_after_freeze", "labels", "notes"]},
        "units": {"total": int(len(units)), "type": units["unit_type"].iloc[0]},
        "detectors": {d: {"description": dets[d], "threshold": round(thr[d]["threshold"], 3)} for d in thr},
        "anomaly_counts": {"total": int(len(an)), "by_severity": an["severity"].value_counts().to_dict(),
                           "by_split": sp["split"].value_counts().to_dict()},
        "top_anomalies": top,
        "early_signals": early_signals(ds, an, units),
        "affected_components": affected_components(ds, top),
        "evaluation": eval_summary(ds),
    }
    return json.loads(json.dumps(facts, default=str))


# ---------------- drafting ----------------
def rules_anomaly_text(t: dict) -> str:
    lab = {1: ", labelled anomalous", 0: ", labelled normal"}.get(t["label"], "")
    parts = [f"{t['severity']} anomaly in {t['unit_id']} ({t['split']} split{lab}), detectors {'+'.join(t['detectors'])}: "
             f"{t['reason']}."]
    if "template" in t["evidence"]:
        parts.append(f"Top event types: {t['evidence']['template']['summary']}.")
    if t["shap_top"]:
        parts.append("SHAP drivers: " + ", ".join(f"{s['template_id']} ({s['value']:+.3f})" for s in t["shap_top"]) + ".")
    cf = t["counterfactual"]
    if cf and cf["steps"]:
        ch = ", ".join(f"{s['template_id']} {fmt(s['from_count'])}->{fmt(s['to_count'])}" for s in cf["steps"])
        parts.append(f"Would look normal if {ch} (score {cf['score_before']:.3f} -> {cf['score_after']:.3f}, "
                     f"threshold {cf['threshold']:.3f}).")
    return " ".join(parts)


def rules_signal_text(s: dict, labelled: bool) -> str:
    what = "a labelled anomalous burst" if labelled else "a High flag"
    return (f"Early signal: {s['flag_unit']} was flagged {fmt(s['lead_minutes'])} min before {what} at "
            f"{s['burst_unit']}.")


def rules_drafts(facts: dict) -> dict:
    lab = facts["dataset"] in LABELLED
    return {"top_anomalies": [{"text": rules_anomaly_text(t), "evidence_ids": t["evidence_ids"],
                               "anomaly_id": t["anomaly_id"]} for t in facts["top_anomalies"]],
            "early_signals": [{"text": rules_signal_text(s, lab), "evidence_ids": s["evidence_ids"],
                               "anomaly_id": s["anomaly_id"]} for s in facts["early_signals"]["signals"]]}


def llm_drafts(facts: dict) -> tuple[dict | None, llm.LLMCallResult]:
    system = ("You are a log analyst. Write one short finding per anomaly and per early signal, using ONLY numbers "
              "and IDs that appear in the facts JSON. Every finding must list its evidence_ids from the facts. "
              "Never say 'causes' or 'proves'. Return {\"top_anomalies\": [{\"anomaly_id\", \"text\", "
              "\"evidence_ids\"}], \"early_signals\": [same]}.")
    res = llm.call_structured(DraftFindingsOutput, system, json.dumps(facts))
    if res.parsed is None:
        return None, res
    drafts = {
        "top_anomalies": [item.model_dump() for item in res.parsed.top_anomalies],
        "early_signals": [item.model_dump() for item in res.parsed.early_signals],
    }
    return drafts, res


def log_analysis(state: AgentState) -> dict:
    t0 = time.perf_counter()
    ds = state["dataset"]
    tr = []
    fallbacks = []
    llm_calls = []
    try:
        if state.get("verdict") == "revise":            # Critic asked for changes: replace flagged findings
            rules = rules_drafts(state["facts"])
            drafts = {k: list(v) for k, v in state["drafts"].items()}
            for issue in state.get("critic_issues", []):
                sec, i = issue["section"], issue["index"]
                if sec not in drafts or i >= len(drafts[sec]):
                    continue
                by_id = {d["anomaly_id"]: d for d in rules.get(sec, [])}
                old = drafts[sec][i]
                drafts[sec][i] = by_id.get(old.get("anomaly_id")) or {"text": "", "evidence_ids": [], "drop": True}
            drafts = {k: [d for d in v if not d.get("drop")] for k, v in drafts.items()}
            lat = round(time.perf_counter() - t0, 4)
            latencies = dict(state.get("agent_latencies_s", {}))
            latencies["log_analysis"] = round(latencies.get("log_analysis", 0.0) + lat, 4)
            tr.append(event("log_analysis", "revise", replaced=len(state.get("critic_issues", [])), latency_s=lat))
            return {"drafts": drafts, "drafted_by": "rules (critic fallback)", "verdict": "",
                    "agent_latencies_s": latencies,
                    "done": [d for d in state["done"] if d != "critic"], "trace": tr}

        facts = build_facts(ds, tr)
        drafts, by, model_used = None, "rules", state.get("model_used")
        if not state.get("no_llm") and llm.candidate_models():
            drafts, res = llm_drafts(facts)
            fallbacks.extend(res.fallbacks_tried)
            llm_calls.append({
                "agent": "log_analysis",
                "model_used": res.model_used,
                "latency_s": res.latency_s,
                "used_structured_output": res.used_structured_output,
                "repaired": res.repaired,
            })
            if drafts is not None:
                by = "llm"
                model_used = res.model_used
            else:
                by = "rules (llm failed)"
        if drafts is None:
            drafts = rules_drafts(facts)
        lat = round(time.perf_counter() - t0, 4)
        latencies = dict(state.get("agent_latencies_s", {}))
        latencies["log_analysis"] = round(latencies.get("log_analysis", 0.0) + lat, 4)
        tr.append(event("log_analysis", "draft", by=by, model_used=model_used, fallbacks_tried=fallbacks,
                        n_top=len(drafts["top_anomalies"]), n_signals=len(drafts["early_signals"]), latency_s=lat))
        (artifacts(ds) / "facts.json").write_text(json.dumps(facts, indent=2))
        return {
            "facts": facts,
            "facts_sections": [facts],
            "drafts": drafts,
            "drafted_by": by,
            "model_used": model_used,
            "fallbacks_tried": fallbacks,
            "llm_calls": llm_calls,
            "agent_latencies_s": latencies,
            "done": state.get("done", []) + ["log_analysis"],
            "trace": tr,
        }
    except Exception as e:                               # noqa: BLE001
        lat = round(time.perf_counter() - t0, 4)
        return {"error": f"log_analysis: {e}", "fallbacks_tried": fallbacks, "llm_calls": llm_calls,
                "trace": tr + [event("log_analysis", "error", detail=str(e), latency_s=lat)]}
