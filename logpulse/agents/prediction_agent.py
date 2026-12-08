"""Prediction agent (tool use). Design v2 §4.1.

1. read the prediction summary (hazard model per horizon, walk-forward, conformal false-alarm rates, drift, SHAP,
   unsupervised risk, episode counts)
2. DECIDE the horizon (15 / 30 / 60 min). LLM picks if present; rules: the tool's recommendation (best validation lift
   over chance). Code checks the horizon exists.
3. facts["prediction"] = every number the text may use; drafts["risk"] = findings: current risk, performance next to
   the baselines, false-alarm calibration, drift, the strongest alarm with its SHAP drivers, precursors.
Unlabelled datasets: every risk sentence says UNSUPERVISED (hard rule 4). Fewer than 5 test episodes: the
performance sentence says so (the Critic checks both).
"""
import json
import math

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.common.config import LABELLED, artifacts

SECTIONS = ["risk"]
NOT_ENOUGH = "Fewer than 5 test episodes: not enough to judge."


def clean(x):
    """NaN -> None, numpy -> python, recursively (facts must be plain JSON)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x.item() if hasattr(x, "item") else x


def available(ds: str) -> bool:
    return (artifacts(ds) / "prediction.json").exists()


def choose_horizon(pred: dict, model, tr: list) -> int:
    options = [int(h) for h in pred["per_horizon"]]
    rec = int(pred["recommended_horizon_min"])
    if model is None or len(options) == 1:
        return rec
    val = {h: pred["per_horizon"][str(h)]["val"] for h in options}
    ans = llm.call_json(model, "Pick the warning horizon in minutes for this system from the options, using the "
                               "validation early-warning numbers (higher lift over chance is better; longer lead helps "
                               "operators). Return {\"horizon_min\": n, \"why\": \"...\"}.", json.dumps(clean(val)))
    h = (ans or {}).get("horizon_min")
    ok = isinstance(h, int) and h in options
    tr.append(event("prediction", "choose_horizon", source="llm" if ok else "rules (llm answer invalid)",
                    horizon=h if ok else rec, why=(ans or {}).get("why")))
    return h if ok else rec


def build_facts(ds: str, tr: list, model=None) -> dict:
    pred = clean(tools.prediction_summary(ds))
    pred["per_horizon"] = {str(k): v for k, v in pred["per_horizon"].items()}
    h = choose_horizon(pred, model, tr)
    ph = pred["per_horizon"][str(h)]
    now = clean(tools.risk_at(ds))
    labelled = ds in LABELLED
    ev = tools.all_evidence(ds).set_index("ref")["evidence_id"]
    level_col, risk_col = (f"level{h}", f"p{h}") if labelled else ("level", "risk")
    facts = {
        "labelled": labelled, "episode_labels": pred["episode_labels"], "episode_rule": pred["episode_rule"],
        "calibration": pred.get("calibration"), "horizon_min": h,
        "constants": {"psi_drift": 0.25, "min_test_episodes": 5},
        "recommended_horizon_min": pred["recommended_horizon_min"], "recommended_by": pred["recommended_by"],
        "episodes_per_split": pred["episodes_per_split"], "test_episodes_scored": pred.get("test_episodes_scored"),
        "enough_test_episodes": pred.get("enough_test_episodes"),
        "test": ph["test"], "val": ph["val"],
        "risk_now": {"start": str(now["start"]), "risk": now.get(risk_col), "level": now.get(level_col),
                     "risk_kind": now["risk_kind"], "evidence_id": ev.get("risk.parquet:step=last")},
        "unsupervised_inputs": pred["unsupervised"]["risk_inputs"],
        "precursors": pred["unsupervised"]["signatures"][:5],
        "evidence": {"test": ev.get(f"prediction.json:horizon={h}:split=test"),
                     "val": ev.get(f"prediction.json:horizon={h}:split=val"),
                     "far": ev.get(f"prediction.json:horizon={h}:false_alarm_rate"),
                     "drift": ev.get("prediction.json:drift"),
                     "precursors": [ev.get(f"precursors.parquet:template_id={s['template_id']}")
                                    for s in pred["unsupervised"]["signatures"][:5]]},
    }
    if labelled:
        facts["false_alarms"] = {"target": ph["conformal_target_far"], "test_frozen": ph["test_far_frozen"],
                                 "test_walk_forward": ph["test_far_walk_forward"]}
        facts["drift"] = pred.get("drift", [])
        top = pred.get("shap_top_alarms", [])[:1]
        facts["top_alarm"] = (top[0] | {"evidence_id": ev.get(f"risk.parquet:step={top[0]['step']}")}) if top else None
    # ---- the two extra targets (8 Dec): major failures only (BGL), block failure from its first events (HDFS) ----
    mp = artifacts(ds) / "prediction_major.json"
    if mp.exists():
        mj = clean(json.loads(mp.read_text()))
        hm = str(mj["recommended_horizon_min"])          # its own validation choice
        facts["major"] = {"horizon_min": int(hm), "rule": mj["episode_rule"].split("; ")[-1].replace("MAJOR only: ", ""),
                          "episodes_per_split": mj["episodes_per_split"], "test": mj["per_horizon"][hm]["test"],
                          "enough_test_episodes": mj.get("enough_test_episodes"),
                          "evidence_id": ev.get(f"prediction_major.json:horizon={hm}:split=test")}
    bp = artifacts(ds) / "block_prediction.json"
    if bp.exists():
        b = clean(json.loads(bp.read_text()))
        N = str(b["recommended_prefix"])
        facts["block_prefix"] = {"N": int(N), "chosen_by": b["recommended_by"], **b["per_prefix"][N],
                                 "evidence_id": ev.get(f"block_prediction.json:N={N}")}
    tr.append(event("prediction", "facts", horizon=h, labelled=labelled, risk_now=facts["risk_now"]["level"],
                    enough_test_episodes=facts["enough_test_episodes"]))
    return facts


# ---------------- drafts ----------------
def m_text(name: str, r: dict) -> str:
    lead = f"median lead {r['median_lead_min']} min" if r.get("median_lead_min") is not None else "no early warning"
    return (f"{name}: early recall {r['early_recall']}, {lead}, {r['false_alarms_day']} false alarms/day, "
            f"lift vs chance {r['lift_vs_chance']}")


def rules_drafts(facts: dict) -> dict:
    p = facts["prediction"]
    h, out = p["horizon_min"], []
    unsup = "" if p["labelled"] else "UNSUPERVISED "
    rn = p["risk_now"]
    if rn["evidence_id"]:
        what = (f"probability {rn['risk']} of a failure episode starting within {h} min" if p["labelled"] else
                f"risk percentile {rn['risk']} ({p['unsupervised_inputs']}; not a probability)")
        out.append({"text": f"{unsup}Risk at the end of the log ({rn['start']}): {rn['level']}, {what}.",
                    "evidence_ids": [rn["evidence_id"]]})
    if p["evidence"]["test"]:
        n = int(max((r["episodes"] for r in p["test"].values()), default=0))
        txt = (f"{unsup}Early warning on the test split ({n} {p['episode_labels']} episodes, {h} min horizon): "
               + "; ".join(m_text(k, r) for k, r in p["test"].items()) + ".")
        if not p["enough_test_episodes"]:
            txt += " " + NOT_ENOUGH
        out.append({"text": txt, "evidence_ids": [p["evidence"]["test"]]})
    if p["labelled"] and p["evidence"]["far"]:
        fa = p["false_alarms"]
        out.append({"text": f"Alarm thresholds were set on validation to alarm on at most {fa['target']['High']} "
                            f"(High) / {fa['target']['Medium']} (Medium) of failure-free steps; on test the trained-once "
                            f"model gives {fa['test_frozen']['High']} / {fa['test_frozen']['Medium+']} and walk-forward "
                            f"{fa['test_walk_forward']['High']} / {fa['test_walk_forward']['Medium+']}.",
                    "evidence_ids": [p["evidence"]["far"]]})
    if p["labelled"] and p.get("drift") and p["evidence"]["drift"]:
        worst = max(p["drift"], key=lambda d: d["share_drifted"])
        out.append({"text": f"Drift: in test fold {worst['fold']} (from {worst['start']}) {worst['share_drifted']} of "
                            f"the features moved away from train (PSI above 0.25), led by "
                            f"{', '.join(worst['top_drifted'])}; walk-forward retraining is the answer to this.",
                    "evidence_ids": [p["evidence"]["drift"]]})
    ta = p.get("top_alarm")
    if ta and ta.get("evidence_id"):
        out.append({"text": f"Strongest test alarm at {ta['start']} (probability {ta['risk']}): top SHAP drivers "
                            + ", ".join(f"{f['feature']} ({f['shap']})" for f in ta["top_features"]) + ".",
                    "evidence_ids": [ta["evidence_id"]]})
    mj = p.get("major")
    if mj and mj["evidence_id"]:
        n = int(max((r["episodes"] for r in mj["test"].values()), default=0))
        txt = (f"Major failures only ({mj['rule']}), {mj['horizon_min']} min horizon, test split ({n} episodes): "
               + "; ".join(m_text(k, r) for k, r in mj["test"].items()) + ".")
        if not mj["enough_test_episodes"]:
            txt += " " + NOT_ENOUGH
        out.append({"text": txt, "evidence_ids": [mj["evidence_id"]]})
    b = p.get("block_prefix")
    if b and b["evidence_id"]:
        e = b["early"]
        out.append({"text": f"Block failure predicted from its first {b['N']} events (chosen by {b['chosen_by']}): on "
                            f"test, precision {b['test']['precision']} ({b['precision_vs_base_rate']}x the base rate "
                            f"{b['test_base_rate']}), recall {b['test']['recall']}, F1 {b['test']['f1']}, MCC "
                            f"{b['test']['mcc']}. {e['caught_before_any_warning']} of "
                            f"{e['anomalous_without_warning_in_prefix']} failing blocks were flagged before their first "
                            f"warning or error line (median lead {e['median_lead_min']} min); the rule 'a warning is "
                            f"already in the prefix' scores F1 {b['baseline_prefix_has_warning']['f1']}.",
                    "evidence_ids": [b["evidence_id"]]})
    sigs = [(s, e) for s, e in zip(p["precursors"], p["evidence"]["precursors"]) if e]
    if sigs:
        out.append({"text": f"{unsup}Precursors seen before failure episodes: " + "; ".join(
            f"{s['template_id']} (lift {s['lift']}, before {s['support']} episodes)" for s, _ in sigs) + ".",
                    "evidence_ids": [e for _, e in sigs]})
    return {"risk": out}


def llm_drafts(model, facts: dict) -> dict | None:
    system = ("You explain failure risk for one system. Use ONLY numbers and IDs from the facts JSON; list "
              "evidence_ids from the facts. Always show metrics next to the baselines (persistence, chance). "
              "If labelled is false, every sentence starts with 'UNSUPERVISED'. If enough_test_episodes is false, "
              f"say exactly '{NOT_ENOUGH}'. Never say 'will fail'. Return {{\"risk\": [{{\"text\", \"evidence_ids\"}}]}}.")
    ans = llm.call_json(model, system, json.dumps(facts["prediction"], default=str))
    if not ans or not isinstance(ans.get("risk"), list):
        return None
    return {"risk": [{"text": str(f.get("text", "")), "evidence_ids": list(f.get("evidence_ids", []))}
                     for f in ans["risk"]]}


def prediction(state: AgentState) -> dict:
    ds = state["dataset"]
    tr = []
    try:
        drafts = dict(state.get("drafts") or {})
        if "risk" in state.get("revise_sections", []):
            rules = rules_drafts(state["facts"])["risk"]
            bad = {i["index"] for i in state.get("critic_issues", []) if i["section"] == "risk"}
            drafts["risk"] = rules if bad else drafts["risk"]          # any problem -> the rules version (by code)
            tr.append(event("prediction", "revise", replaced=len(bad)))
            return {"drafts": drafts, "revise_sections": [s for s in state["revise_sections"] if s not in SECTIONS],
                    "done": state.get("done", []) + ["prediction"], "trace": tr}
        facts = dict(state["facts"])
        if not available(ds):
            facts["prediction"] = None
            drafts["risk"] = []
            tr.append(event("prediction", "skip", reason="prediction outputs missing: run `cli correlate`"))
            return {"facts": facts, "drafts": drafts, "done": state.get("done", []) + ["prediction"], "trace": tr}
        model = None if state.get("no_llm") else llm.get_llm()
        facts["prediction"] = build_facts(ds, tr, model)
        d, by = (llm_drafts(model, facts) if model is not None else None), "rules"
        if model is not None:
            by = f"llm:{llm.model_name()}" if d else "rules (llm failed)"
        drafts.update(d or rules_drafts(facts))
        tr.append(event("prediction", "draft", by=by, n_findings=len(drafts["risk"])))
        return {"facts": facts, "drafts": drafts, "drafted_by_prediction": by,
                "done": state.get("done", []) + ["prediction"], "trace": tr}
    except Exception as e:                               # noqa: BLE001
        return {"error": f"prediction: {e}", "trace": tr + [event("prediction", "error", detail=str(e))]}
