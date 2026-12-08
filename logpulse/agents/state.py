"""Shared LangGraph state + trace helper."""
import operator
import time
from typing import Annotated, Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    dataset: str
    goal: str
    no_llm: bool
    plan: list[str]            # node names, checked against DEPENDS
    done: list[str]            # nodes finished (in order)
    replans: int
    error: Optional[str]
    parser_report: dict
    facts: dict                # Day 1 facts JSON (whitelisted numbers & IDs)
    facts_sections: list[dict] # Generalized list of facts sections (today's facts, later facts_day2)
    drafts: dict               # {"top_anomalies": [...], "early_signals": [...]}, each {"text","evidence_ids","anomaly_id"}
    drafted_by: str            # "llm" | "rules" | "rules (llm failed)" | "rules (gate fallback)"
    model_used: Optional[str]
    fallbacks_tried: Annotated[list[dict], operator.add]
    agent_latencies_s: dict[str, float]
    llm_calls: Annotated[list[dict], operator.add]
    critic_revisions_by_agent: dict[str, int]
    gate_rejections_by_agent: dict[str, int]
    critic_rounds: int
    verdict: str               # "approved" | "revise"
    critic_issues: list[dict]
    findings: dict
    gate: dict
    trace: Annotated[list[dict], operator.add]     # every node appends here


def event(node: str, action: str, **detail: Any) -> dict:
    return {"t": round(time.time(), 3), "node": node, "action": action, **detail}
