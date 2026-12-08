"""Correlation agent (ReAct + tools when an LLM is present; rules path otherwise). Design v2 §4.1.

1. read the correlation summary (stable edges, PCMCI agreement, test confirmation, Hawkes)
2. DECIDE which incidents to investigate (<= K of the 20 biggest, test split first). LLM picks if present; rules:
   linked incidents first, then the biggest. Code checks the choice is in the candidate list.
3. per incident (<= MAX_CALLS tool calls): get_incident, incident_chain, root_causes
4. facts["correlation"] = every number the text may use; drafts["event_chains"] = one finding per incident with
   evidence IDs and the edge claims ({cause, effect}) the Skeptic Critic will try to refute.
Wording: "precedes and predicts", never "causes" (hard rule 11).
On "revise": findings with problems are replaced by their rules version, without the refuted links.
"""
import json

from logpulse.agents import llm, tools
from logpulse.agents.state import AgentState, event
from logpulse.common.config import processed

K = 5
MAX_CALLS = 6
SECTIONS = ["event_chains"]


def available(ds: str) -> bool:
    return all((processed(ds) / f).exists() for f in ["incidents.parquet", "incident_links.parquet",
                                                     "rootcause.parquet", "causal_edges.parquet", "evidence_d2.parquet"])


def choose_incidents(ds: str, cands, model, tr: list) -> list[str]:
    ids = list(cands["incident_id"])
    rules = list(cands.sort_values(["linked", "n_anomalies", "incident_id"], ascending=[False, False, True])
                 ["incident_id"].head(K))
    if model is None:
        return rules
    view = cands[["incident_id", "start", "n_anomalies", "n_high", "linked", "top_event_types"]].astype(str)
    ans = llm.call_json(model, f"You pick which incidents to investigate for event chains. Pick at most {K}; prefer "
                               "linked incidents and large ones. Return {\"incidents\": [ids]}.",
                        view.to_json(orient="records"))
    pick = [i for i in (ans or {}).get("incidents", []) if i in ids][:K]
    tr.append(event("correlation", "choose", source="llm" if pick else "rules (llm answer invalid)", picked=pick or rules))
    return pick or rules


def build_facts(ds: str, tr: list, model=None) -> dict:
    summary = tools.correlation_summary(ds)
    cands = tools.list_incidents(ds, 20, split="test")
    if len(cands) < K:
        cands = tools.list_incidents(ds, 20)
    chosen = choose_incidents(ds, cands, model, tr) if len(cands) else []
    chains = []
    for iid in chosen:
        calls = 0
        inc = tools.get_incident(ds, iid); calls += 1
        links = tools.incident_chain(ds, iid); calls += 1
        rc = tools.root_causes(ds, iid); calls += 1
        assert calls <= MAX_CALLS
        evs = [inc["incident_evidence_id"]] + [r["evidence_id"] for r in rc]
        for l in links:
            evs += l["evidence_ids"] + tools.edge_evidence(ds, l["via_cause"], l["via_effect"])
        chains.append({
            "incident_id": iid, "kind": inc["kind"], "start": str(inc["start"]), "end": str(inc["end"]),
            "split": inc["split"], "n_anomalies": int(inc["n_anomalies"]), "n_high": int(inc["n_high"]),
            "duration_min": float(inc["duration_min"]), "event_types": inc["event_types"],
            "root_causes": [{k: r[k] for k in ["rank", "template_id", "name", "score", "in_incident", "evidence_id"]}
                            for r in rc],
            "links": [{k: l[k] for k in ["src_incident", "dst_incident", "via_cause", "via_cause_name", "via_effect",
                                         "via_effect_name", "gap_min", "weight", "shared_component"]} for l in links],
            "evidence_ids": list(dict.fromkeys(e for e in evs if e)), "tool_calls": calls})
        tr.append(event("correlation", "investigate", incident_id=iid, links=len(links), root_causes=len(rc),
                        tool_calls=calls))
    edges = tools.causal_edges(ds, 5)
    return {"summary": summary, "chains": chains, "constants": {"link_window_min": 60},
            "top_edges": [{k: e[k] for k in ["cause", "cause_name", "effect", "effect_name", "lag_s", "strength",
                                              "selection", "pcmci_agrees", "test_gain", "evidence_id"]} for e in edges]}


# ---------------- drafts ----------------
def chain_text(c: dict, refuted: set) -> tuple[str, list[dict]]:
    parts = [f"Incident {c['incident_id']} ({c['kind']}, {c['start']} to {c['end']}, {c['split']} split): "
             f"{c['n_anomalies']} High/Medium anomalies ({c['n_high']} High)."]
    if c["root_causes"]:
        parts.append("Origin candidates (personalized PageRank): " + "; ".join(
            f"{r['template_id']} '{r['name']}' ({r['score']})" for r in c["root_causes"]) + ".")
    claims, kept = [], []
    for l in c["links"]:
        if (l["via_cause"], l["via_effect"]) in refuted:
            continue
        kept.append(f"{l['src_incident']} precedes {l['dst_incident']} by {l['gap_min']} min via "
                    f"{l['via_cause']} '{l['via_cause_name']}' -> {l['via_effect']} '{l['via_effect_name']}' "
                    f"(edge weight {l['weight']})")
        claims.append({"cause": l["via_cause"], "effect": l["via_effect"]})
    parts.append(("Chain: " + "; ".join(kept) + ". These links precede and predict; they are statistical, not proof.")
                 if kept else "No linked incident within 60 min survives the checks.")
    return " ".join(parts), claims


def edge_text(e: dict) -> str:
    return (f"{e['cause']} '{e['cause_name']}' precedes and predicts {e['effect']} '{e['effect_name']}' "
            f"(lag {e['lag_s']} s, strength {e['strength']}, stable in {e['selection']} of bootstraps, "
            f"PCMCI {'agrees' if e['pcmci_agrees'] else 'does not agree'}, test gain {e['test_gain']}).")


def rules_drafts(facts: dict, refuted: set | None = None) -> dict:
    refuted = refuted or set()
    out = []
    for c in facts["correlation"]["chains"]:
        text, claims = chain_text(c, refuted)
        out.append({"text": text, "evidence_ids": c["evidence_ids"], "incident_id": c["incident_id"], "claims": claims})
    for e in facts["correlation"]["top_edges"][:3]:
        if (e["cause"], e["effect"]) in refuted or not e["evidence_id"]:
            continue
        out.append({"text": edge_text(e), "evidence_ids": [e["evidence_id"]],
                    "claims": [{"cause": e["cause"], "effect": e["effect"]}]})
    return {"event_chains": out}


def llm_drafts(model, facts: dict) -> dict | None:
    system = ("You write event-chain findings for log incidents. Use ONLY numbers and IDs from the facts JSON. One "
              "finding per chain and per top edge; list evidence_ids from the facts; list the edges you rely on as "
              "claims [{cause, effect}]. Say 'precedes and predicts', never 'causes' or 'proves'. "
              "Return {\"event_chains\": [{\"text\", \"evidence_ids\", \"incident_id\", \"claims\"}]}.")
    ans = llm.call_json(model, system, json.dumps(facts["correlation"], default=str))
    if not ans or not isinstance(ans.get("event_chains"), list):
        return None
    return {"event_chains": [{"text": str(f.get("text", "")), "evidence_ids": list(f.get("evidence_ids", [])),
                              "incident_id": f.get("incident_id"), "claims": list(f.get("claims", []))}
                             for f in ans["event_chains"]]}


def correlation(state: AgentState) -> dict:
    ds = state["dataset"]
    tr = []
    try:
        drafts = dict(state.get("drafts") or {})
        if "event_chains" in state.get("revise_sections", []):
            refuted = {tuple(x) for x in state.get("refuted", [])}
            rules = rules_drafts(state["facts"], refuted)["event_chains"]
            by_inc = {d.get("incident_id"): d for d in rules if d.get("incident_id")}
            bad = {i["index"] for i in state.get("critic_issues", []) if i["section"] == "event_chains"}
            new = []
            for i, d in enumerate(drafts["event_chains"]):
                if i not in bad:
                    new.append(d)
                elif d.get("incident_id") in by_inc:
                    new.append(by_inc[d["incident_id"]])          # rules version without the refuted links
            drafts["event_chains"] = new
            tr.append(event("correlation", "revise", replaced=len(bad), refuted=sorted(map(list, refuted))))
            return {"drafts": drafts, "revise_sections": [s for s in state["revise_sections"] if s not in SECTIONS],
                    "done": state.get("done", []) + ["correlation"], "trace": tr}
        facts = dict(state["facts"])
        if not available(ds):
            facts["correlation"] = {"summary": {}, "chains": [], "top_edges": [],
                                    "note": "correlation outputs missing: run `python -m logpulse.cli correlate`"}
            drafts["event_chains"] = []
            tr.append(event("correlation", "skip", reason=facts["correlation"]["note"]))
            return {"facts": facts, "drafts": drafts, "done": state.get("done", []) + ["correlation"], "trace": tr}
        model = None if state.get("no_llm") else llm.get_llm()
        facts["correlation"] = build_facts(ds, tr, model)
        d, by = (llm_drafts(model, facts) if model is not None else None), "rules"
        if model is not None:
            by = f"llm:{llm.model_name()}" if d else "rules (llm failed)"
        drafts.update(d or rules_drafts(facts))
        tr.append(event("correlation", "draft", by=by, n_chains=len(facts["correlation"]["chains"]),
                        n_findings=len(drafts["event_chains"])))
        return {"facts": facts, "drafts": drafts, "drafted_by_correlation": by,
                "done": state.get("done", []) + ["correlation"], "trace": tr}
    except Exception as e:                               # noqa: BLE001
        return {"error": f"correlation: {e}", "trace": tr + [event("correlation", "error", detail=str(e))]}
