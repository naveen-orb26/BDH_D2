"""Code gate: the final check. Every number and ID in the findings must exist in the facts sections.
pass -> findings.json as drafted | fail -> rules-only summary (the same facts, written by code)."""
import json
import time

from logpulse.agents.critic import fact_index
from logpulse.agents.log_analysis import build_facts, rules_drafts
from logpulse.agents.state import AgentState, event
from logpulse.agents.validator import registered_sections, section_agent
from logpulse.common.config import processed
from logpulse.common.schema import Finding, Findings


def gate(state: AgentState) -> dict:
    t0 = time.perf_counter()
    ds = state["dataset"]
    tr = []
    facts = state.get("facts")
    facts_sections = state.get("facts_sections")
    if not facts and not facts_sections:         # upstream failed: rebuild facts by code
        facts = build_facts(ds, tr)
        facts_sections = [facts]
    elif not facts_sections:
        facts_sections = [facts]
    elif not facts:
        facts = facts_sections[0]

    drafts = state.get("drafts") or rules_drafts(facts)
    by = state.get("drafted_by", "rules")
    model_used = state.get("model_used")
    idx = fact_index(ds, facts_sections)

    sections = registered_sections(drafts)
    failures = []
    gate_rej_by_agent = dict(state.get("gate_rejections_by_agent", {}))
    for s in sections:
        agent_name = section_agent(s)
        for i, f in enumerate(drafts.get(s, [])):
            p = idx.check(f.get("text", ""), f.get("evidence_ids", []))
            if p:
                failures.append({"section": s, "agent": agent_name, "index": i, "problems": p})
                gate_rej_by_agent[agent_name] = gate_rej_by_agent.get(agent_name, 0) + 1

    passed = not failures and not state.get("error")
    if not passed:
        drafts, by = rules_drafts(facts), "rules (gate fallback)"
        failures_after = [
            1 for s in registered_sections(drafts)
            for f in drafts.get(s, []) if idx.check(f["text"], f["evidence_ids"])
        ]
        tr.append(event("gate", "fallback", failures=failures, gate_rejections_by_agent=gate_rej_by_agent,
                        rules_failures=len(failures_after)))

    lat = round(time.perf_counter() - t0, 4)
    latencies = dict(state.get("agent_latencies_s", {}))
    latencies["gate"] = round(latencies.get("gate", 0.0) + lat, 4)
    critic_rev = dict(state.get("critic_revisions_by_agent", {}))
    fallbacks = list(state.get("fallbacks_tried", []))
    rejections = {
        "critic_revisions_by_agent": critic_rev,
        "gate_rejections_by_agent": gate_rej_by_agent,
        "total_critic_revisions": int(sum(critic_rev.values())),
        "total_gate_rejections": int(sum(gate_rej_by_agent.values())),
    }

    findings = Findings(
        dataset_profile=facts["profile"],
        top_anomalies=[Finding(**f) for f in drafts.get("top_anomalies", [])],
        early_signals=[Finding(**f) for f in drafts.get("early_signals", [])],
        affected_components=facts["affected_components"],
        evaluation=facts["evaluation"],
        generated_by=by,
    ).model_dump()
    findings["model_used"] = model_used
    findings["fallbacks_tried"] = fallbacks
    findings["agent_latencies_s"] = latencies
    findings["llm_calls"] = list(state.get("llm_calls", []))
    findings["rejections"] = rejections
    findings["early_signals_summary"] = {k: v for k, v in facts["early_signals"].items() if k != "signals"}
    findings["anomaly_counts"] = facts["anomaly_counts"]
    findings["critic"] = {"rounds": state.get("critic_rounds", 0), "verdict": state.get("verdict")}
    findings["gate"] = {"passed": passed, "failures": failures}
    (processed(ds) / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    tr.append(event(
        "gate", "write_findings",
        passed=passed, generated_by=by, model_used=model_used,
        fallbacks_tried=fallbacks, agent_latencies_s=latencies, rejections=rejections,
        n_findings=len(findings["top_anomalies"]) + len(findings["early_signals"]), latency_s=lat,
    ))
    return {"findings": findings, "gate": findings["gate"], "agent_latencies_s": latencies,
            "gate_rejections_by_agent": gate_rej_by_agent, "done": state.get("done", []) + ["gate"], "trace": tr}
