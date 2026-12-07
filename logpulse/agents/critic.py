"""Critic agent (reflection). Checks each finding against the evidence:
- every number exists in the facts, every evidence ID exists (validator)
- no overclaiming words ("causes", "proves", "definitely", "will fail")
- the severity named in the text matches the anomaly
- spot check: recompute the unit's line count from units.parquet and compare with the facts
LLM (if any) can add "overstated" notes; the code checks decide. Max 2 rounds, then the code gate is final."""
import re

import pandas as pd

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.agents.validator import FactIndex
from logpulse.common.config import processed

OVERCLAIM = re.compile(r"\b(causes?|caused|proves?|proven|definitely|certainly|will fail|guarantee\w*)\b", re.I)


def fact_index(ds: str, facts: dict) -> FactIndex:
    ev = set(pd.read_parquet(processed(ds) / "evidence.parquet", columns=["evidence_id"])["evidence_id"])
    an = set(pd.read_parquet(processed(ds) / "anomalies.parquet", columns=["anomaly_id"])["anomaly_id"])
    return FactIndex(facts, ev, an)


def critic(state: AgentState) -> dict:
    ds, facts = state["dataset"], state["facts"]
    tr = []
    try:
        idx = fact_index(ds, facts)
        by_id = {t["anomaly_id"]: t for t in facts["top_anomalies"]}
        issues = []
        for sec in ["top_anomalies", "early_signals"]:
            for i, f in enumerate(state["drafts"][sec]):
                problems = idx.check(f["text"], f["evidence_ids"])
                if OVERCLAIM.search(f["text"]):
                    problems.append("overstated: " + OVERCLAIM.search(f["text"]).group(0))
                t = by_id.get(f.get("anomaly_id"))
                if sec == "top_anomalies" and t:
                    sev = re.match(r"\s*(High|Medium|Low)\b", f["text"])
                    if sev and sev.group(1) != t["severity"]:
                        problems.append(f"severity says {sev.group(1)}, anomaly is {t['severity']}")
                    n = tools.recompute_stat(ds, t["unit_id"], "n_lines")
                    if t["baseline"] and n != t["baseline"]["n_lines"]:
                        problems.append(f"recomputed n_lines {n} != facts {t['baseline']['n_lines']}")
                if problems:
                    issues.append({"section": sec, "index": i, "problems": problems})
        rounds = state.get("critic_rounds", 0) + 1
        verdict = "revise" if issues and rounds < 2 else "approved"
        tr.append(event("critic", "review", round=rounds, verdict=verdict, issues=issues,
                        checked=sum(len(v) for v in state["drafts"].values()),
                        llm=None if state.get("no_llm") or not llm.model_name() else llm.model_name()))
        return {"verdict": verdict, "critic_issues": issues, "critic_rounds": rounds,
                "done": state.get("done", []) + ["critic"], "trace": tr}
    except Exception as e:                       # noqa: BLE001
        return {"error": f"critic: {e}", "trace": tr + [event("critic", "error", detail=str(e))]}


def route_after_critic(state: AgentState) -> str:
    if state.get("error"):
        return "orchestrator"
    return "log_analysis" if state.get("verdict") == "revise" else "gate"
