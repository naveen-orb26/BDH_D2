"""Orchestrator: plan-and-execute supervisor.
The LLM (if any) proposes a step plan; code checks it against the dependency graph. Default plan if the LLM is
off, fails, or proposes an invalid plan. On a node failure it replans (max 2) with the steps not yet done."""
import time

from pydantic import BaseModel

from logpulse.agents import llm
from logpulse.agents.state import AgentState, event

STEPS = {"parser": "check parsed data (parse rate, templates); run the pipeline if outputs are missing",
         "log_analysis": "pick detectors from the registry, investigate the top anomalies, draft findings",
         "critic": "check every claim against evidence (max 2 rounds)",
         "gate": "code gate: every number and ID must exist; write findings.json"}
DEPENDS = {"parser": [], "log_analysis": ["parser"], "critic": ["log_analysis"], "gate": ["critic"]}
DEFAULT_PLAN = ["parser", "log_analysis", "critic", "gate"]
MAX_REPLANS = 2


class OrchestratorPlan(BaseModel):
    plan: list[str]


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
    t0 = time.perf_counter()
    done = state.get("done", [])
    replans = state.get("replans", 0) + (1 if state.get("error") else 0)
    default = [s for s in DEFAULT_PLAN if s not in done]
    plan, source = default, "default plan"
    model_used = state.get("model_used")
    fallbacks = []
    llm_calls = []

    if not state.get("no_llm") and llm.candidate_models():
        res = llm.call_structured(
            OrchestratorPlan,
            "You plan a log-analysis run. Steps available: " + str(STEPS)
            + f". Dependencies: {DEPENDS}. Already done: {done}.",
            f"Goal: {state.get('goal')}. Dataset: {state['dataset']}. Return {{\"plan\": [steps]}}.",
        )
        fallbacks.extend(res.fallbacks_tried)
        if res.parsed is not None or res.fallbacks_tried:
            llm_calls.append({
                "agent": "orchestrator",
                "model_used": res.model_used,
                "latency_s": res.latency_s,
                "used_structured_output": res.used_structured_output,
                "repaired": res.repaired,
            })
        if res.parsed is not None:
            proposed = res.parsed.plan
            ok_p, why = plan_ok(proposed, done)
            if ok_p:
                plan, source = proposed, f"llm:{res.model_used}"
                model_used = model_used or res.model_used
            else:
                source = f"default plan (llm plan rejected: {why})"

    ok, why = plan_ok(plan, done)
    lat = round(time.perf_counter() - t0, 4)
    latencies = dict(state.get("agent_latencies_s", {}))
    latencies["orchestrator"] = round(latencies.get("orchestrator", 0.0) + lat, 4)
    tr = [event("orchestrator", "plan", plan=plan, source=source, check=why, replans=replans,
                after_error=state.get("error"), latency_s=lat, model_used=model_used,
                fallbacks_tried=fallbacks)]
    return {
        "plan": done + plan,
        "replans": replans,
        "error": None,
        "model_used": model_used,
        "fallbacks_tried": fallbacks,
        "llm_calls": llm_calls,
        "agent_latencies_s": latencies,
        "trace": tr,
    }


def route(state: AgentState) -> str:
    """Next node: critic loop first, then the first plan step not done yet."""
    if state.get("error"):
        return "orchestrator" if state.get("replans", 0) < MAX_REPLANS else "gate"
    done = state.get("done", [])
    for s in state.get("plan", DEFAULT_PLAN):
        if s not in done:
            return s
    return "__end__"
