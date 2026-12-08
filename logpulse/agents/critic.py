"""Critic agent (reflection). Checks each finding across registered sections and facts sections:
- every number exists in at least one facts section, every evidence/anomaly ID exists (FactIndex)
- no overclaiming words ("causes", "proves", "definitely", "will fail")
- the severity named in the text matches the anomaly
- spot check: recompute the unit's line count from units.parquet and compare with the facts
Code checks decide; counts rejections/revisions per agent. Max 2 rounds, then the code gate is final."""
import re
import time

import pandas as pd

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.agents.validator import FactIndex, registered_sections, section_agent
from logpulse.common.config import processed

OVERCLAIM = re.compile(r"\b(causes?|caused|proves?|proven|definitely|certainly|will fail|guarantee\w*)\b", re.I)


def fact_index(ds: str, facts_or_sections: dict | list[dict]) -> FactIndex:
    ev = set(pd.read_parquet(processed(ds) / "evidence.parquet", columns=["evidence_id"])["evidence_id"])
    an = set(pd.read_parquet(processed(ds) / "anomalies.parquet", columns=["anomaly_id"])["anomaly_id"])
    return FactIndex(facts_or_sections, ev, an)


def critic(state: AgentState) -> dict:
    t0 = time.perf_counter()
    ds = state["dataset"]
    facts_sections = state.get("facts_sections") or ([state["facts"]] if state.get("facts") else [])
    facts = state.get("facts") or (facts_sections[0] if facts_sections else {})
    tr = []
    try:
        idx = fact_index(ds, facts_sections)
        by_id = {t["anomaly_id"]: t for t in facts.get("top_anomalies", [])}
        drafts = state.get("drafts", {})
        sections = registered_sections(drafts)
        issues = []
        revisions_by_agent = dict(state.get("critic_revisions_by_agent", {}))
        checked = 0

        for sec in sections:
            agent_name = section_agent(sec)
            for i, f in enumerate(drafts.get(sec, [])):
                checked += 1
                problems = idx.check(f.get("text", ""), f.get("evidence_ids", []))
                if OVERCLAIM.search(f.get("text", "")):
                    problems.append("overstated: " + OVERCLAIM.search(f.get("text", "")).group(0))
                t = by_id.get(f.get("anomaly_id"))
                if sec == "top_anomalies" and t:
                    sev = re.match(r"\s*(High|Medium|Low)\b", f.get("text", ""))
                    if sev and sev.group(1) != t["severity"]:
                        problems.append(f"severity says {sev.group(1)}, anomaly is {t['severity']}")
                    n = tools.recompute_stat(ds, t["unit_id"], "n_lines")
                    if t.get("baseline") and n != t["baseline"]["n_lines"]:
                        problems.append(f"recomputed n_lines {n} != facts {t['baseline']['n_lines']}")
                if problems:
                    issues.append({"section": sec, "agent": agent_name, "index": i, "problems": problems})
                    revisions_by_agent[agent_name] = revisions_by_agent.get(agent_name, 0) + 1

        rounds = state.get("critic_rounds", 0) + 1
        verdict = "revise" if issues and rounds < 2 else "approved"
        lat = round(time.perf_counter() - t0, 4)
        latencies = dict(state.get("agent_latencies_s", {}))
        latencies["critic"] = round(latencies.get("critic", 0.0) + lat, 4)
        tr.append(event(
            "critic", "review",
            round=rounds, verdict=verdict, issues=issues, checked=checked,
            revisions_by_agent=revisions_by_agent, latency_s=lat,
            llm=None if state.get("no_llm") else state.get("model_used") or llm.model_name(),
        ))
        return {
            "verdict": verdict,
            "critic_issues": issues,
            "critic_rounds": rounds,
            "critic_revisions_by_agent": revisions_by_agent,
            "agent_latencies_s": latencies,
            "done": state.get("done", []) + ["critic"],
            "trace": tr,
        }
    except Exception as e:                       # noqa: BLE001
        lat = round(time.perf_counter() - t0, 4)
        return {"error": f"critic: {e}", "trace": tr + [event("critic", "error", detail=str(e), latency_s=lat)]}


def route_after_critic(state: AgentState) -> str:
    if state.get("error"):
        return "orchestrator"
    return "log_analysis" if state.get("verdict") == "revise" else "gate"
