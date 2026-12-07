"""Parser agent (ReAct when an LLM is present).
Rules path: check the dataset's parsed outputs exist and the parse rate is >= 99%; if outputs are missing, run the
pipeline (parse -> profile -> chunk -> detect -> evaluate). LLM path adds: propose a header regex for a low parse
rate (tested with test_layout, accepted only at >= 99%, max 3 tries) and short names for the top templates
(checked by code: <= 6 words, no digits). The adapter in code stays the source of truth."""
import json
import re

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.common.config import artifacts

MIN_PARSE_RATE = 0.99


def run_pipeline(dataset: str) -> None:
    from logpulse.detect.features import build_units
    from logpulse.detect.run import run_detection
    from logpulse.eval.evaluator import evaluate
    from logpulse.ingest.parser import parse_dataset
    from logpulse.ingest.profile import build_profile
    parse_dataset(dataset)
    build_profile(dataset)
    build_units(dataset)
    run_detection(dataset)
    evaluate(dataset)


def parser_agent(state: AgentState) -> dict:
    ds = state["dataset"]
    tr = []
    try:
        ready = tools.outputs_ready(ds)
        tr.append(event("parser", "tool:outputs_ready", result=ready))
        if not all(ready.values()):
            tr.append(event("parser", "run_pipeline", reason="outputs missing"))
            run_pipeline(ds)
        prof = tools.profile(ds)
        rate = 1 - prof["unparsed_rate"]
        report = {"parse_rate": round(rate, 6), "templates": prof["templates"], "ok": rate >= MIN_PARSE_RATE,
                  "named_by": "rules"}
        tr.append(event("parser", "tool:profile", parse_rate=report["parse_rate"], templates=prof["templates"]))
        model = None if state.get("no_llm") else llm.get_llm()
        if model is not None:
            report.update(_llm_steps(ds, model, rate, prof, tr))
        if not report["ok"]:
            tr.append(event("parser", "warning", detail=f"parse rate {rate:.4f} below {MIN_PARSE_RATE}"))
        return {"parser_report": report, "done": state.get("done", []) + ["parser"], "trace": tr}
    except Exception as e:                       # noqa: BLE001
        return {"error": f"parser: {e}", "trace": tr + [event("parser", "error", detail=str(e))]}


def _llm_steps(ds, model, rate, prof, tr) -> dict:
    out = {}
    if rate < MIN_PARSE_RATE:                    # propose a better layout, max 3 tries
        for attempt in range(3):
            ans = llm.call_json(model, "Propose a Python regex with named groups ts, component, level, message "
                                       "for these log lines.", "\n".join(tools.sample_lines(ds, 20)))
            pat = (ans or {}).get("pattern")
            if not pat:
                break
            try:
                r = tools.test_layout(ds, pat)
            except re.error:
                r = 0.0
            tr.append(event("parser", "tool:test_layout", attempt=attempt + 1, rate=round(r, 4)))
            if r >= MIN_PARSE_RATE:
                out["proposed_layout"] = {"pattern": pat, "rate": r, "status": "proposal - adapter unchanged"}
                break
    top = prof["top_templates"][:10]
    ans = llm.call_json(model, "Give each log template a short name (max 6 words, no digits) and a category from "
                               "[error, timeout, warning, restart, auth, network, storage, info].",
                        json.dumps([{"template_id": t["template_id"], "name": t["name"]} for t in top]))
    names = {}
    for t in (ans or {}).get("templates", []):
        n = str(t.get("name", ""))
        if t.get("template_id") and 0 < len(n.split()) <= 6 and not re.search(r"\d", n):
            names[t["template_id"]] = {"name": n, "category": t.get("category")}
    if names:
        (artifacts(ds) / "template_names_llm.json").write_text(json.dumps(names, indent=2))
        out["named_by"] = f"llm:{llm.model_name()} ({len(names)} names, checked by code)"
        tr.append(event("parser", "save_template_names", n=len(names)))
    return out
