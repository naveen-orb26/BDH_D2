"""Orchestrator: plan-and-execute supervisor.
The LLM (if any) proposes a step plan; code checks it against the dependency graph. Default plan if the LLM is
off, fails, or proposes an invalid plan. On a node failure it replans (max 2) with the steps not yet done."""
from logpulse.agents import llm
from logpulse.agents.state import AgentState, event

STEPS = {"parser": "check parsed data (parse rate, templates); run the pipeline if outputs are missing",
         "log_analysis": "pick detectors from the registry, investigate the top anomalies, draft findings",
         "correlation": "link incidents into event chains (stable edges, Hawkes, root-cause PageRank)",
         "prediction": "pick the warning horizon, explain the risk next to baselines (hazard model / unsupervised risk)",
         "critic": "check every claim against evidence (max 2 rounds)",
         "gate": "code gate: every number and ID must exist; write findings.json"}
DEPENDS = {"parser": [], "log_analysis": ["parser"], "correlation": ["log_analysis"], "prediction": ["log_analysis"],
           "critic": ["log_analysis"], "gate": ["critic"]}
DEFAULT_PLAN = ["parser", "log_analysis", "correlation", "prediction", "critic", "gate"]
SECTION_OWNER = {"top_anomalies": "log_analysis", "early_signals": "log_analysis", "event_chains": "correlation",
                 "risk": "prediction"}
MAX_REPLANS = 2 


def plan_ok(plan: list[str], done: list[str]) -> tuple[bool, str]:
    seen = set(done)
    for s in plan:
        if s not in STEPS:
            return False, f"unknown step {s!r}"
        missing = [d for d in DEPENDS[s] if d not in seen]
        if missing:
            return False, f"{s} needs {missing} first"
        seen.add(s)
    if "gate" not in seen:
        return False, "plan must end at the gate"
    return True, "ok"


def orchestrator(state: AgentState) -> dict:
    done = state.get("done", [])
    replans = state.get("replans", 0) + (1 if state.get("error") else 0)
    default = [s for s in DEFAULT_PLAN if s not in done]
    plan, source = default, "default plan"
    model = None if state.get("no_llm") else llm.get_llm()
    if model is not None:
        ans = llm.call_json(model, "You plan a log-analysis run. Steps available: " + str(STEPS)
                            + f". Dependencies: {DEPENDS}. Already done: {done}.",
                            f"Goal: {state.get('goal')}. Dataset: {state['dataset']}. Return {{\"plan\": [steps]}}.")
        proposed = (ans or {}).get("plan")
        if isinstance(proposed, list):
            ok, why = plan_ok(proposed, done)
            plan, source = (proposed, f"llm:{llm.model_name()}") if ok else (default, f"default plan (llm plan rejected: {why})")
    ok, why = plan_ok(plan, done)
    tr = [event("orchestrator", "plan", plan=plan, source=source, check=why, replans=replans,
                after_error=state.get("error"))]
    return {"plan": done + plan, "replans": replans, "error": None, "trace": tr}


def route(state: AgentState) -> str:
    """Next node: critic loop first, then the first plan step not done yet."""
    if state.get("error"):
        return "orchestrator" if state.get("replans", 0) < MAX_REPLANS else "gate"
    done = state.get("done", [])
    for s in state.get("plan", DEFAULT_PLAN):
        if s not in done:
            return s
    return "__end__"
