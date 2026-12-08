"""Advisor graph with human approval (3b phase B).
advise -> approve (LangGraph interrupt: the graph PAUSES here until a human decides) -> record.
State is saved in a SQLite checkpointer (runs/advisor_checkpoints.sqlite), so a paused question survives
Streamlit reruns and restarts. Approving only records the decision; nothing is ever executed."""
import json
import sqlite3
import uuid
from datetime import datetime
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from logpulse.agents import advisor
from logpulse.common.config import RUNS_DIR

DB = RUNS_DIR / "advisor_checkpoints.sqlite"
APPROVALS = RUNS_DIR / "approvals.jsonl"


class AdvisorState(TypedDict, total=False):
    dataset: str
    question: str
    result: dict          # answer, actions, evidence_ids, generated_by, problems, llm_note
    decisions: dict       # action index (str) -> "approve" | "reject"
    recorded: list


def advise(state: AdvisorState) -> dict:
    r = advisor.ask(state["dataset"], state["question"])
    keep = {k: r.get(k) for k in ("answer", "actions", "evidence_ids", "generated_by", "problems", "llm_note",
                                  "intents", "llm_trace")}
    return {"result": json.loads(json.dumps(keep, default=str))}


def approve(state: AdvisorState) -> dict:
    actions = state["result"]["actions"]
    if not actions:
        return {"decisions": {}}
    # PAUSE: the UI shows these actions; Command(resume={...}) continues the graph with the human's decisions
    decisions = interrupt({"question": state["question"], "actions": actions})
    return {"decisions": {str(k): v for k, v in decisions.items()}}


def record(state: AdvisorState) -> dict:
    rows = []
    for i, d in sorted(state.get("decisions", {}).items(), key=lambda x: int(x[0])):
        a = state["result"]["actions"][int(i)]
        rows.append({"time": datetime.now().isoformat(timespec="seconds"), "dataset": state["dataset"],
                     "question": state["question"], "action": a["action"], "runbook_id": a["runbook_id"],
                     "confidence": a["confidence"], "evidence_ids": a["evidence_ids"], "decision": d,
                     "status": "approved, not executed" if d == "approve" else "rejected"})
    if rows:
        RUNS_DIR.mkdir(exist_ok=True)
        with APPROVALS.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return {"recorded": rows}


def build():
    g = StateGraph(AdvisorState)
    g.add_node("advise", advise)
    g.add_node("approve", approve)
    g.add_node("record", record)
    g.add_edge(START, "advise")
    g.add_edge("advise", "approve")
    g.add_edge("approve", "record")
    g.add_edge("record", END)
    RUNS_DIR.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(DB, check_same_thread=False))
    return g.compile(checkpointer=saver)


_GRAPH = None


def graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build()
    return _GRAPH


def start(dataset: str, question: str) -> dict:
    """Run until the approval pause. Returns {thread_id, result, waiting}."""
    tid = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": tid}}
    graph().invoke({"dataset": dataset, "question": question}, cfg)
    snap = graph().get_state(cfg)
    return {"thread_id": tid, "result": snap.values["result"], "waiting": bool(snap.next)}


def resume(thread_id: str, decisions: dict) -> list:
    """Continue a paused graph with {action index: 'approve'|'reject'}; returns the recorded rows."""
    cfg = {"configurable": {"thread_id": thread_id}}
    out = graph().invoke(Command(resume=decisions), cfg)
    return out.get("recorded", [])


def status(thread_id: str) -> dict:
    snap = graph().get_state({"configurable": {"thread_id": thread_id}})
    return {"waiting": bool(snap.next), "next": list(snap.next), "recorded": snap.values.get("recorded", [])}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    s = start("bgl", "What should I do?")
    print("paused:", s["waiting"], "| actions:", len(s["result"]["actions"]), "| by", s["result"]["generated_by"])
    print("status before:", status(s["thread_id"]))
    rows = resume(s["thread_id"], {"0": "approve", "1": "reject"})
    print("recorded:", [(r["decision"], r["status"]) for r in rows])
    print("status after:", status(s["thread_id"]))
