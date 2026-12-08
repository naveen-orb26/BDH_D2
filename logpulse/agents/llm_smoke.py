"""One tool-calling smoke test for the configured LLM (CLAUDE.md: 'run one tool-calling smoke test').
Run: .venv\\Scripts\\python -m logpulse.agents.llm_smoke
Prints the model name and whether the model (1) answered and (2) called a LogPulse tool correctly."""
import os

from langchain_core.tools import tool

from logpulse.agents import tools as T
from logpulse.agents.llm import get_llm, model_name


@tool
def risk_now(dataset: str) -> dict:
    """Latest risk level for one dataset (hdfs, bgl, windows, healthapp, openssh, proxifier)."""
    r = T.risk_at(dataset)
    return {"dataset": dataset, "level": r["level"], "risk": round(float(r["risk"]), 3), "kind": r["risk_kind"]}

 
def main() -> int:
    name = model_name()
    print(f"LLM_MODEL = {name!r}; GOOGLE_API_KEY set: {bool(os.environ.get('GOOGLE_API_KEY'))}")
    llm = get_llm()
    if llm is None:
        print("FAIL: no model (LLM_MODEL unset or package missing). Agents use the rules path.")
        return 1
    try:
        msg = llm.bind_tools([risk_now]).invoke("What is the current risk level of the openssh system? Use the tool.")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: call error: {type(e).__name__}: {str(e)[:300]}")
        return 1
    calls = getattr(msg, "tool_calls", []) or []
    print(f"tool calls: {calls}")
    if not calls or calls[0]["name"] != "risk_now" or calls[0]["args"].get("dataset") != "openssh":
        print("FAIL: the model did not call risk_now(dataset='openssh')")
        return 1
    print(f"tool result: {risk_now.invoke(calls[0]['args'])}")
    print("OK: model answered and called the tool correctly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
