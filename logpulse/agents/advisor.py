"""Advisor agent (3b, phase A, rules path).
Answers the three Day 2 questions with tools + runbooks:
  why   - "Why is X happening?"        -> incident, origin candidates, chain, Skeptic status
  what  - "What should I do?"          -> runbook actions (proposals only) with code-computed confidence
  risk  - "Which system is most at risk?" -> latest risk per dataset (labelled ranked; UNSUPERVISED listed apart)
Every number in the answer comes from a tool output and is checked by the validator; actions are
proposals that wait for a human (nothing executes)."""
import json
import re

import pandas as pd
 
from logpulse.agents import tools
from logpulse.agents.runbooks import MIN_BM25, search_runbooks
from logpulse.agents.validator import FactIndex
from logpulse.common.config import DATASETS, LABELLED, processed

CAVEAT = "Links precede and predict; they are statistical, not proof."


def intent(question: str) -> list[str]:
    q = question.lower()
    out = []
    if re.search(r"\bwhy\b|happening|cause|reason|explain", q):
        out.append("why")
    if re.search(r"\bdo\b|should|fix|action|recommend|mitigat|resolve", q):
        out.append("what")
    if re.search(r"risk|most at risk|which system|predict|next", q):
        out.append("risk")
    return out or ["why", "what"]


def _pick_incident(dataset: str, incident_id: str | None) -> dict | None:
    if incident_id:
        return tools.get_incident(dataset, incident_id)
    top = tools.list_incidents(dataset, 1, split="test")
    if top.empty:
        top = tools.list_incidents(dataset, 1)
    return None if top.empty else tools.get_incident(dataset, top["incident_id"].iloc[0])


def _refuted(dataset: str) -> set[tuple[str, str]]:
    p = processed(dataset) / "findings.json"
    if not p.exists():
        return set()
    return {tuple(e) for e in json.loads(p.read_text()).get("refuted", [])}


def confidence(dataset: str, match: dict, refuted_in_chain: bool) -> tuple[str, list[str]]:
    """High/Medium/Low from evidence strength, computed in code (never by the LLM)."""
    pts, why = 0, []
    if len(match["shared_triggers"]) >= 2:
        pts += 1
        why.append("several trigger event types present")
    if match["bm25"] >= 2 * MIN_BM25:
        pts += 1
        why.append("strong text match")
    if dataset in LABELLED:
        pts += 1
        why.append("real labels")
    else:
        why.append("UNSUPERVISED: no labels")
    if refuted_in_chain:
        pts -= 1
        why.append("an edge in the chain was refuted by the Skeptic")
    return ("High" if pts >= 3 else "Medium" if pts == 2 else "Low"), why


def answer_why(dataset: str, inc: dict, facts: dict, ev: list[str]) -> str:
    rc = tools.root_causes(dataset, inc["incident_id"])[:3]
    chain = tools.incident_chain(dataset, inc["incident_id"])
    refuted = _refuted(dataset)
    facts["incident"] = {k: str(v) if k in ("start", "end") else v for k, v in inc.items()
                         if k in ("incident_id", "kind", "start", "end", "n_anomalies", "n_high", "split")}
    facts["origin_candidates"] = rc
    facts["chain"] = chain
    ev += [inc["incident_evidence_id"]] + [r["evidence_id"] for r in rc if r.get("evidence_id")]
    lines = [f"Incident {inc['incident_id']} ({inc['kind']}, {inc['start']} to {inc['end']}, {inc['split']} split): "
             f"{inc['n_anomalies']} High/Medium anomalies ({inc['n_high']} High)."]
    if rc:
        lines.append("Origin candidates (personalized PageRank over the stable edges): "
                     + "; ".join(f"{r['template_id']} '{r['name']}' ({r['score']})" for r in rc) + ".")
    for l in chain:
        bad = (l["via_cause"], l["via_effect"]) in refuted
        lines.append(f"Linked: {l['src_incident']} → {l['dst_incident']} via {l['via_cause']} → {l['via_effect']}"
                     + (" (REFUTED by the Skeptic, ignore)" if bad else "") + ".")
        ev += l["evidence_ids"]
    if not chain:
        lines.append("No linked incident within the link window.")
    lines.append(CAVEAT)
    return " ".join(lines)


def expected_impact(dataset: str, inc: dict, triggers: list[str]) -> dict:
    """Measured, not guessed: of the incident's anomalies that have a counterfactual, how many would look normal
    if only the runbook's trigger event types were removed (Day 1 counterfactual: D2/D5 score below threshold)."""
    ids = list(inc["anomaly_ids"])
    with_cf = covered = 0
    for a in ids:
        cf = tools.counterfactual(dataset, a)
        if not cf:
            continue
        with_cf += 1
        if cf["reached_normal"] and all(s["template_id"] in triggers for s in cf["steps"]):
            covered += 1
    return {"anomalies": len(ids), "with_counterfactual": with_cf, "back_to_normal": covered}


def answer_what(dataset: str, inc: dict, question: str, facts: dict, ev: list[str]) -> tuple[str, list[dict]]:
    rc = tools.root_causes(dataset, inc["incident_id"])
    types = list(inc["top_event_types"]) + [r["template_id"] for r in rc[:5]]
    names = " ".join(e["name"] or "" for e in inc["event_types"]) + " " + " ".join(r["name"] or "" for r in rc[:5])
    m = search_runbooks(dataset, question + " " + names, types)
    facts["runbook_search"] = m["candidates"]
    ev += [inc["incident_evidence_id"]] + [r["evidence_id"] for r in rc[:3] if r.get("evidence_id")]
    if m["withheld"]:
        return (f"No runbook matches strongly enough ({m['reason']}). Withholding a recommendation; "
                f"see the evidence for incident {inc['incident_id']}."), []
    best = m["best"]
    refuted = _refuted(dataset)
    chain = tools.incident_chain(dataset, inc["incident_id"])
    bad = any((l["via_cause"], l["via_effect"]) in refuted for l in chain)
    level, why = confidence(dataset, best, bad)
    facts["confidence"] = {"level": level, "reasons": why}
    book = best["book"]
    imp = expected_impact(dataset, inc, book["triggers"])
    facts["expected_impact"] = imp
    imp_txt = (f"Measured impact: {imp['back_to_normal']} of {imp['with_counterfactual']} anomalies with a "
               f"counterfactual would look normal if only this runbook's trigger event types were removed."
               if imp["with_counterfactual"] else "No counterfactual available to measure the impact.")
    actions = [{"action": a, "runbook_id": book["id"], "confidence": level,
                "expected_impact": imp_txt + " Verify: " + book["sections"].get("How to verify", ""),
                "evidence_ids": list(dict.fromkeys(i for i in ev if i)), "status": "proposed"}
               for a in book["actions"]]
    facts["n_actions"] = len(actions)
    text = (f"Matched runbook {book['id']} '{book['title']}' (shares {', '.join(best['shared_triggers'])} with incident "
            f"{inc['incident_id']}). Confidence {level}: {', '.join(why)}. "
            f"{imp_txt} {len(actions)} proposed actions wait for human approval; nothing is executed.")
    return text, actions


def answer_risk(facts: dict, ev: list[str]) -> str:
    rows = []
    for ds in DATASETS:
        try:
            r = tools.risk_at(ds)
        except FileNotFoundError:
            continue
        rows.append({"dataset": ds, "level": r["level"], "risk": round(float(r["risk"]), 3),
                     "kind": r["risk_kind"], "labelled": ds in LABELLED})
        e = tools._ev_id(ds, "risk.parquet:step=last")
        if e:
            ev.append(e)
    facts["risk"] = rows
    order = {"High": 0, "Medium": 1, "Low": 2}
    lab = sorted([r for r in rows if r["labelled"]], key=lambda r: (order[r["level"]], -r["risk"]))
    uns = sorted([r for r in rows if not r["labelled"]], key=lambda r: (order[r["level"]], -r["risk"]))
    txt = "Labelled systems (probability of failure within the horizon): " + "; ".join(
        f"{r['dataset']} {r['level']} ({r['risk']})" for r in lab) + "."
    txt += " UNSUPERVISED systems (percentile, not a probability; not comparable with the above): " + "; ".join(
        f"{r['dataset']} {r['level']} ({r['risk']})" for r in uns) + "."
    if lab:
        txt += f" Most at risk among labelled systems: {lab[0]['dataset']}."
    return txt


def rules_ask(dataset: str, question: str, incident_id: str | None = None) -> dict:
    """Rules path: one question -> {intents, answer, actions, evidence_ids, facts, problems}. [] = validated."""
    facts, ev, parts, actions = {}, [], [], []
    intents = intent(question)
    inc = _pick_incident(dataset, incident_id) if {"why", "what"} & set(intents) else None
    if "why" in intents and inc:
        parts.append(answer_why(dataset, inc, facts, ev))
    if "what" in intents and inc:
        t, actions = answer_what(dataset, inc, question, facts, ev)
        parts.append(t)
    if "risk" in intents:
        parts.append(answer_risk(facts, ev))
    if not parts:
        parts.append(f"No incident found for {dataset}.")
    text = "\n\n".join(parts)
    ev = list(dict.fromkeys(i for i in ev if i))
    # code gate: every number must be in the tool outputs, every ID must exist
    all_ev = set(tools.all_evidence(dataset)["evidence_id"])
    if "risk" in intents:
        for ds in DATASETS:
            try:
                all_ev |= set(tools.all_evidence(ds)["evidence_id"])
            except FileNotFoundError:
                pass
    problems = FactIndex(facts, all_ev, set(), _incident_ids(dataset)).check(text, ev)
    return {"dataset": dataset, "question": question, "intents": intents, "answer": text, "actions": actions,
            "evidence_ids": ev, "facts": facts, "problems": problems, "generated_by": "rules"}


def _incident_ids(dataset: str) -> set[str]:
    return set(pd.read_parquet(processed(dataset) / "incidents.parquet", columns=["incident_id"])["incident_id"])


def _all_evidence_ids() -> set[str]:
    ids = set()
    for ds in DATASETS:
        try:
            ids |= set(tools.all_evidence(ds)["evidence_id"])
        except FileNotFoundError:
            pass
    return ids


def ask(dataset: str, question: str, incident_id: str | None = None, use_llm: bool = True) -> dict:
    """LLM path when a model is configured (ReAct over read tools), else / on any failure the rules path.
    The LLM's text is gated like every finding: numbers must be in the tool results it saw, IDs must exist,
    no 'causes/proves'. Actions and confidence are always computed by code, never by the LLM."""
    rules = rules_ask(dataset, question, incident_id)
    from logpulse.agents.llm import get_llm, model_name
    llm = get_llm() if use_llm else None
    if llm is None:
        return rules
    from logpulse.agents.critic import overclaim
    out = llm_ask(dataset, question, llm)
    if out is None:
        return {**rules, "llm_note": "LLM call failed; rules answer shown"}
    text, ev = str(out.get("answer", "")), [e for e in out.get("evidence_ids", []) if isinstance(e, str)]
    problems = FactIndex(out["facts"], _all_evidence_ids(), set(), _incident_ids(dataset)).check(text, ev)
    if overclaim(text):
        problems.append(f"overclaim: '{overclaim(text)}'")
    if problems:
        return {**rules, "llm_note": "LLM answer rejected by the code gate (" + "; ".join(problems[:4])
                + "); rules answer shown", "llm_trace": out["trace"]}
    actions, facts = [], dict(out["facts"])
    inc = tools.get_incident(dataset, out["incident_id"]) if out.get("incident_id") else None
    if inc and ("what" in rules["intents"] or any(s["tool"] == "recommend" for s in out["trace"])):
        _, actions = answer_what(dataset, inc, question, {}, [])
    return {"dataset": dataset, "question": question, "intents": rules["intents"], "answer": text,
            "actions": actions, "evidence_ids": list(dict.fromkeys(ev)), "facts": facts, "problems": [],
            "generated_by": f"llm:{model_name()}", "llm_trace": out["trace"]}


# ---------------- LLM path (ReAct): the model picks tools and writes; code computes, validates, gates ----------------
MAX_ROUNDS = 6
BUDGET_S = float(__import__('os').environ.get('ADVISOR_LLM_BUDGET_S', 45))  # total LLM time, then rules
SYSTEM = ("You are the LogPulse Advisor for the '{ds}' log dataset. Answer the operator's question using ONLY the "
          "tools. Rules: every number you write must appear in a tool result; cite evidence IDs (EV-...) and "
          "incident IDs (I-...) from tool results; links between event types 'precede and predict' - never say they "
          "cause or prove anything; if no runbook matches, say you withhold a recommendation. Actions are proposals "
          "that a human approves. Finish with one JSON object: "
          '{{"answer": "<text>", "incident_id": "<I-... or null>", "evidence_ids": ["EV-..."]}}')


def _lc_tools(dataset: str, log: dict):
    from langchain_core.tools import tool

    def keep(name, out):
        log[f"{name}_{len(log)}"] = out
        return out

    @tool
    def top_incidents(split: str = "test") -> list:
        """Largest incidents in a split (train, val or test): id, kind, start, end, anomaly counts, event types."""
        df = tools.list_incidents(dataset, 5, split=split)
        cols = ["incident_id", "kind", "start", "end", "n_anomalies", "n_high", "top_event_types", "linked"]
        rows = [{k: (str(v) if k in ("start", "end") else list(v) if k == "top_event_types" else v)
                 for k, v in r.items()} for r in df[cols].to_dict("records")]
        return keep("top_incidents", rows)

    @tool
    def incident_details(incident_id: str) -> dict:
        """One incident: summary, origin candidates (PageRank) and linked incidents, with evidence IDs."""
        inc = tools.get_incident(dataset, incident_id)
        if not inc:
            return {"error": "unknown incident"}
        f, ev = {}, []
        text = answer_why(dataset, inc, f, ev)
        return keep("incident_details", {"summary": text, "evidence_ids": ev, **f})

    @tool
    def recommend(incident_id: str, question: str) -> dict:
        """Runbook search for an incident (BM25 + trigger event types; may withhold). Returns the proposed actions
        with code-computed confidence and measured impact."""
        inc = tools.get_incident(dataset, incident_id)
        if not inc:
            return {"error": "unknown incident"}
        f, ev = {}, []
        text, actions = answer_what(dataset, inc, question, f, ev)
        return keep("recommend", {"summary": text, "actions": [a["action"] for a in actions],
                                  "evidence_ids": ev, **{k: v for k, v in f.items() if k != "runbook_search"}})

    @tool
    def risk_overview() -> dict:
        """Latest risk level for all 6 systems (labelled = probability; UNSUPERVISED = percentile)."""
        f, ev = {}, []
        text = answer_risk(f, ev)
        return keep("risk_overview", {"summary": text, "evidence_ids": ev, **f})

    return [top_incidents, incident_details, recommend, risk_overview]


def llm_ask(dataset: str, question: str, llm) -> dict | None:
    """ReAct loop. Returns {answer, incident_id, evidence_ids, facts, trace} or None on any failure."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from logpulse.agents.llm import mask_text
    log: dict = {}
    lc = _lc_tools(dataset, log)
    by_name = {t.name: t for t in lc}
    model = llm.bind_tools(lc)
    msgs = [SystemMessage(content=SYSTEM.format(ds=dataset)), HumanMessage(content=mask_text(question))]
    trace = []
    try:
        import time
        t0 = time.monotonic()
        for _ in range(MAX_ROUNDS):
            if time.monotonic() - t0 > BUDGET_S:
                print(f"[advisor] LLM time budget {BUDGET_S:.0f} s used up; rules answer shown")
                return None
            msg = model.invoke(msgs)
            msgs.append(msg)
            calls = getattr(msg, "tool_calls", []) or []
            if not calls:
                out = msg.content if isinstance(msg.content, str) else " ".join(
                    c.get("text", "") for c in msg.content if isinstance(c, dict))
                m = re.search(r"\{.*\}", out, re.S)
                final = json.loads(m.group(0)) if m else {"answer": out, "incident_id": None, "evidence_ids": []}
                return {**final, "facts": log, "trace": trace}
            for c in calls:
                trace.append({"tool": c["name"], "args": c["args"]})
                res = by_name[c["name"]].invoke(c["args"]) if c["name"] in by_name else {"error": "unknown tool"}
                msgs.append(ToolMessage(content=mask_text(json.dumps(res, default=str)), tool_call_id=c["id"]))
        # tool budget used up: force the final answer with tools switched off
        msgs.append(HumanMessage(content="Stop calling tools. Give the final JSON object now."))
        msg = llm.invoke(msgs)
        out = msg.content if isinstance(msg.content, str) else " ".join(
            c.get("text", "") for c in msg.content if isinstance(c, dict))
        m = re.search(r"\{.*\}", out, re.S)
        if m:
            return {**json.loads(m.group(0)), "facts": log, "trace": trace}
    except Exception as e:  # noqa: BLE001 - any failure -> rules fallback
        print(f"[advisor] LLM path failed: {type(e).__name__}: {str(e)[:200]}")
        return None
    return None


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ds = sys.argv[1] if len(sys.argv) > 1 else "openssh"
    for q in ["Why is this happening?", "What should I do?", "Which system is most at risk?"]:
        r = ask(ds, q)
        print(f"\n### {q}\n{r['answer']}\nactions: {len(r['actions'])}  evidence: {r['evidence_ids'][:5]}  "
              f"problems: {r['problems']}")
