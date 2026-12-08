"""Parser agent (uses LLM structured output when configured, else rules).
Rules path: check the dataset's parsed outputs exist and the parse rate is >= 99%; if outputs are missing, run the
pipeline (parse -> profile -> chunk -> detect -> evaluate). LLM path adds: propose a header regex for a low parse
rate (tested with test_layout, accepted only at >= 99%, max 3 tries) and short names for the top templates
(checked by code: <= 6 words, no digits). The adapter in code stays the source of truth."""
import json
import re
import time

from pydantic import BaseModel

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.common.config import artifacts

MIN_PARSE_RATE = 0.99


class LayoutProposal(BaseModel):
    pattern: str


class TemplateNameItem(BaseModel):
    template_id: str
    name: str
    category: str = "info"


class TemplateNamesProposal(BaseModel):
    templates: list[TemplateNameItem]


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
    t0 = time.perf_counter()
    ds = state["dataset"]
    tr = []
    fallbacks = []
    llm_calls = []
    model_used = state.get("model_used")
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
        if not state.get("no_llm") and llm.candidate_models():
            extra, used = _llm_steps(ds, rate, prof, tr, fallbacks, llm_calls)
            report.update(extra)
            if used:
                model_used = model_used or used
        if not report["ok"]:
            tr.append(event("parser", "warning", detail=f"parse rate {rate:.4f} below {MIN_PARSE_RATE}"))
        lat = round(time.perf_counter() - t0, 4)
        latencies = dict(state.get("agent_latencies_s", {}))
        latencies["parser"] = round(latencies.get("parser", 0.0) + lat, 4)
        tr.append(event("parser", "done", latency_s=lat, named_by=report["named_by"]))
        return {
            "parser_report": report,
            "model_used": model_used,
            "fallbacks_tried": fallbacks,
            "llm_calls": llm_calls,
            "agent_latencies_s": latencies,
            "done": state.get("done", []) + ["parser"],
            "trace": tr,
        }
    except Exception as e:                       # noqa: BLE001
        lat = round(time.perf_counter() - t0, 4)
        return {"error": f"parser: {e}", "fallbacks_tried": fallbacks, "llm_calls": llm_calls,
                "trace": tr + [event("parser", "error", detail=str(e), latency_s=lat)]}


def _llm_steps(ds, rate, prof, tr, fallbacks: list, llm_calls: list) -> tuple[dict, str | None]:
    out = {}
    used_model = None
    if rate < MIN_PARSE_RATE:                    # propose a better layout, max 3 tries
        for attempt in range(3):
            res = llm.call_structured(
                LayoutProposal,
                "Propose a Python regex with named groups ts, component, level, message for these log lines.",
                "\n".join(tools.sample_lines(ds, 20)),
            )
            fallbacks.extend(res.fallbacks_tried)
            llm_calls.append({"agent": "parser", "step": "layout", "model_used": res.model_used,
                              "latency_s": res.latency_s, "repaired": res.repaired})
            if res.parsed is None:
                break
            used_model = used_model or res.model_used
            pat = res.parsed.pattern
            try:
                r = tools.test_layout(ds, pat)
            except re.error:
                r = 0.0
            tr.append(event("parser", "tool:test_layout", attempt=attempt + 1, rate=round(r, 4)))
            if r >= MIN_PARSE_RATE:
                out["proposed_layout"] = {"pattern": pat, "rate": r, "status": "proposal - adapter unchanged"}
                break

    top = prof["top_templates"][:10]
    res = llm.call_structured(
        TemplateNamesProposal,
        "Give each log template a short name (max 6 words, no digits) and a category from "
        "[error, timeout, warning, restart, auth, network, storage, info].",
        json.dumps([{"template_id": t["template_id"], "name": t["name"]} for t in top]),
    )
    fallbacks.extend(res.fallbacks_tried)
    if res.parsed is not None or res.fallbacks_tried:
        llm_calls.append({"agent": "parser", "step": "template_names", "model_used": res.model_used,
                          "latency_s": res.latency_s, "repaired": res.repaired})
    names = {}
    if res.parsed is not None:
        used_model = used_model or res.model_used
        for t in res.parsed.templates:
            n = str(t.name or "")
            if t.template_id and 0 < len(n.split()) <= 6 and not re.search(r"\d", n):
                names[t.template_id] = {"name": n, "category": t.category}
    if names:
        (artifacts(ds) / "template_names_llm.json").write_text(json.dumps(names, indent=2))
        out["named_by"] = f"llm:{used_model} ({len(names)} names, checked by code)"
        tr.append(event("parser", "save_template_names", n=len(names), model_used=used_model))
    return out, used_model
