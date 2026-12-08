"""Code gate: the final check. Every number and ID in the findings must exist in the facts.
pass -> findings.json as drafted | fail -> rules-only summary (the same facts, written by code)."""
import json

from logpulse.agents import correlation, prediction_agent
from logpulse.agents.critic import SECTIONS, fact_index
from logpulse.agents.log_analysis import build_facts, rules_drafts
from logpulse.agents.state import AgentState, event
from logpulse.common.config import artifacts, processed
from logpulse.common.schema import Finding, Findings

 
def gate(state: AgentState) -> dict:
    ds = state["dataset"]
    tr = []
    facts = state.get("facts")
    if not facts:                                # upstream failed: rebuild facts by code
        facts = build_facts(ds, tr)
    refuted = {tuple(x) for x in state.get("refuted", [])}

    def all_rules() -> dict:
        d = rules_drafts(facts)
        if facts.get("correlation") is not None:
            d |= correlation.rules_drafts(facts, refuted)
        if facts.get("prediction"):
            d |= prediction_agent.rules_drafts(facts)
        return d

    drafts = state.get("drafts") or all_rules()
    by = state.get("drafted_by", "rules")
    idx = fact_index(ds, facts)
    failures = [{"section": s, "index": i, "problems": p} for s in SECTIONS
                for i, f in enumerate(drafts.get(s, [])) if (p := idx.check(f["text"], f["evidence_ids"]))]
    # a finding that still leans on a refuted edge cannot pass
    failures += [{"section": "event_chains", "index": i, "problems": ["uses a refuted edge"]}
                 for i, f in enumerate(drafts.get("event_chains", []))
                 if any((c.get("cause"), c.get("effect")) in refuted for c in f.get("claims", []))]
    passed = not failures and not state.get("error")
    if not passed:
        drafts, by = all_rules(), "rules (gate fallback)"
        failures_after = [1 for s in drafts for f in drafts[s] if idx.check(f["text"], f["evidence_ids"])]
        tr.append(event("gate", "fallback", failures=failures, rules_failures=len(failures_after)))
    findings = Findings(
        dataset_profile=facts["profile"],
        top_anomalies=[Finding(**f) for f in drafts["top_anomalies"]],
        early_signals=[Finding(**f) for f in drafts["early_signals"]],
        event_chains=[Finding(**f) for f in drafts.get("event_chains", [])],
        risk=[Finding(**f) for f in drafts.get("risk", [])],
        affected_components=facts["affected_components"],
        evaluation=facts["evaluation"],
        generated_by=by,
    ).model_dump()
    findings["early_signals_summary"] = {k: v for k, v in facts["early_signals"].items() if k != "signals"}
    findings["anomaly_counts"] = facts["anomaly_counts"]
    findings["critic"] = {"rounds": state.get("critic_rounds", 0), "verdict": state.get("verdict")}
    findings["skeptic"] = state.get("skeptic", [])
    findings["refuted"] = sorted(map(list, refuted))
    findings["correlation"] = facts.get("correlation")
    findings["prediction"] = facts.get("prediction")
    findings["drafted_by_section"] = {"log_analysis": by, "correlation": state.get("drafted_by_correlation", "rules"),
                                      "prediction": state.get("drafted_by_prediction", "rules")}
    findings["gate"] = {"passed": passed, "failures": failures}
    (processed(ds) / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    (artifacts(ds) / "facts.json").write_text(json.dumps(facts, indent=2, default=str))   # final facts incl. Day 2
    tr.append(event("gate", "write_findings", passed=passed, generated_by=by,
                    n_findings=len(findings["top_anomalies"]) + len(findings["early_signals"])))
    return {"findings": findings, "gate": findings["gate"], "done": state.get("done", []) + ["gate"], "trace": tr}
