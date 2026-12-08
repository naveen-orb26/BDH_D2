"""LangGraph wiring: Orchestrator -> Parser -> Log Analysis -> Critic (loop <= 2) -> Code gate -> findings.
Trace of every step -> runs/<dataset>_<time>.jsonl (+ runs/<dataset>_latest.jsonl for the UI).

    python -m logpulse.cli analyse --dataset openssh [--no-llm]
"""
import json
import time

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from logpulse.agents import llm
from logpulse.agents.critic import critic, route_after_critic
from logpulse.agents.gate import gate
from logpulse.agents.log_analysis import log_analysis
from logpulse.agents.orchestrator import orchestrator, route
from logpulse.agents.parser_agent import parser_agent
from logpulse.agents.state import AgentState, event
from logpulse.common.config import RUNS_DIR


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("orchestrator", orchestrator)
    g.add_node("parser", parser_agent)
    g.add_node("log_analysis", log_analysis)
    g.add_node("critic", critic)
    g.add_node("gate", gate)
    g.add_edge(START, "orchestrator")
    nxt = {"parser": "parser", "log_analysis": "log_analysis", "critic": "critic", "gate": "gate",
           "orchestrator": "orchestrator", "__end__": END}
    for node in ["orchestrator", "parser", "log_analysis"]:
        g.add_conditional_edges(node, route, nxt)
    g.add_conditional_edges("critic", route_after_critic,
                            {"log_analysis": "log_analysis", "gate": "gate", "orchestrator": "orchestrator"})
    g.add_edge("gate", END)
    # SQLite checkpointer needs the extra package langgraph-checkpoint-sqlite (not installed yet): in-memory for now
    return g.compile(checkpointer=InMemorySaver())


def run_agents(dataset: str, no_llm: bool = False, goal: str = "find and explain anomalies with evidence") -> dict:
    t0 = time.time()
    using = None if no_llm else llm.model_name()
    print(f"[{dataset}] agents: LLM = {using or 'none (rules path)'}")
    state = {
        "dataset": dataset,
        "goal": goal,
        "no_llm": no_llm,
        "done": [],
        "replans": 0,
        "critic_rounds": 0,
        "fallbacks_tried": [],
        "llm_calls": [],
        "agent_latencies_s": {},
        "critic_revisions_by_agent": {},
        "gate_rejections_by_agent": {},
        "trace": [event("graph", "start", dataset=dataset, goal=goal, llm=using or "none")],
    }
    out = build_graph().invoke(state, config={"configurable": {"thread_id": f"{dataset}-{int(t0)}"},
                                              "recursion_limit": 30})
    f = out["findings"]
    trace = out["trace"] + [event(
        "graph", "end",
        seconds=round(time.time() - t0, 1),
        generated_by=f.get("generated_by"),
        model_used=f.get("model_used"),
        fallbacks_tried=f.get("fallbacks_tried", []),
        agent_latencies_s=f.get("agent_latencies_s", {}),
        rejections=f.get("rejections", {}),
    )]
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for path in [RUNS_DIR / f"{dataset}_{stamp}.jsonl", RUNS_DIR / f"{dataset}_latest.jsonl"]:
        path.write_text("\n".join(json.dumps(e, default=str) for e in trace) + "\n")
    print(f"[{dataset}] findings: {len(f['top_anomalies'])} anomalies, {len(f['early_signals'])} early signals, "
          f"generated_by={f['generated_by']}, model_used={f.get('model_used')}, "
          f"critic rounds={f['critic']['rounds']} ({f['critic']['verdict']}), "
          f"gate passed={f['gate']['passed']}; {len(trace)} trace events in {time.time() - t0:.1f}s")
    return f
