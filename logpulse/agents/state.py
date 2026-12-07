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
    facts: dict                # the ONLY source of numbers for agent text
    drafts: dict               # {"top_anomalies": [...], "early_signals": [...]}, each {"text","evidence_ids","anomaly_id"}
    drafted_by: str            # "llm:<model>" or "rules"
    critic_rounds: int
    verdict: str               # "approved" | "revise"
    critic_issues: list[dict]
    findings: dict
    gate: dict
    trace: Annotated[list[dict], operator.add]     # every node appends here


def event(node: str, action: str, **detail: Any) -> dict:
    return {"t": round(time.time(), 3), "node": node, "action": action, **detail}
