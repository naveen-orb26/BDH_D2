"""Code gate: the final check. Every number and ID in the findings must exist in the facts.
pass -> findings.json as drafted | fail -> rules-only summary (the same facts, written by code)."""
import json

from logpulse.agents.critic import fact_index
from logpulse.agents.log_analysis import build_facts, rules_drafts
from logpulse.agents.state import AgentState, event
from logpulse.common.config import processed
from logpulse.common.schema import Finding, Findings


def gate(state: AgentState) -> dict:
    ds = state["dataset"]
    tr = []
    facts = state.get("facts")
    if not facts:                                # upstream failed: rebuild facts by code
        facts = build_facts(ds, tr)
    drafts = state.get("drafts") or rules_drafts(facts)
    by = state.get("drafted_by", "rules")
    idx = fact_index(ds, facts)
    failures = [{"section": s, "index": i, "problems": p} for s in ["top_anomalies", "early_signals"]
                for i, f in enumerate(drafts[s]) if (p := idx.check(f["text"], f["evidence_ids"]))]
    passed = not failures and not state.get("error")
    if not passed:
        drafts, by = rules_drafts(facts), "rules (gate fallback)"
        failures_after = [1 for s in drafts for f in drafts[s] if idx.check(f["text"], f["evidence_ids"])]
        tr.append(event("gate", "fallback", failures=failures, rules_failures=len(failures_after)))
    findings = Findings(
        dataset_profile=facts["profile"],
        top_anomalies=[Finding(**f) for f in drafts["top_anomalies"]],
        early_signals=[Finding(**f) for f in drafts["early_signals"]],
        affected_components=facts["affected_components"],
        evaluation=facts["evaluation"],
        generated_by=by,
    ).model_dump()
    findings["early_signals_summary"] = {k: v for k, v in facts["early_signals"].items() if k != "signals"}
    findings["anomaly_counts"] = facts["anomaly_counts"]
    findings["critic"] = {"rounds": state.get("critic_rounds", 0), "verdict": state.get("verdict")}
    findings["gate"] = {"passed": passed, "failures": failures}
    (processed(ds) / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    tr.append(event("gate", "write_findings", passed=passed, generated_by=by,
                    n_findings=len(findings["top_anomalies"]) + len(findings["early_signals"])))
    return {"findings": findings, "gate": findings["gate"], "done": state.get("done", []) + ["gate"], "trace": tr}
