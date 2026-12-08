"""Critic agent (reflection) + Skeptic (Day 2, design v2 A1). Checks each finding against the evidence:
- every number exists in the facts, every evidence / anomaly / incident ID exists (validator)
- no overclaiming words ("causes", "proves", "definitely", "will fail", "due to", "because of")
- the severity named in the text matches the anomaly; spot check: recompute the unit's line count
- Skeptic (event chains): every claimed edge cause -> effect must survive refutation tools: a block-shuffle test
  (the real edge beats 95% of shuffled copies), a common-driver test (it survives when the strongest other predictor
  is added) and time order. A refuted claim is removed: the Correlation agent rewrites the finding without it.
- risk: unlabelled datasets must say UNSUPERVISED (hard rule 4); with < 5 test episodes the performance finding must
  say it is not enough to judge.
On "revise" each flagged section goes back to the node that wrote it. Max 2 rounds, then the code gate is final."""
import re

import pandas as pd

from logpulse.agents import llm, tools
from logpulse.agents.orchestrator import SECTION_OWNER, route
from logpulse.agents.prediction_agent import NOT_ENOUGH
from logpulse.agents.state import AgentState, event
from logpulse.agents.validator import FactIndex
from logpulse.common.config import LABELLED, processed

OVERCLAIM = re.compile(r"\b(causes?|caused|proves?|proven|definitely|certainly|will fail|guarantee\w*|due to|because of)\b", re.I)
NEGATED = re.compile(r"\b(do|does|did) not (prove|cause)\b", re.I)    # "they do not prove a cause" is the honest caveat
MAX_REFUTATIONS = 12
SECTIONS = ["top_anomalies", "early_signals", "event_chains", "risk"]


def fact_index(ds: str, facts: dict) -> FactIndex:
    ev = set(tools.all_evidence(ds)["evidence_id"])
    an = set(pd.read_parquet(processed(ds) / "anomalies.parquet", columns=["anomaly_id"])["anomaly_id"])
    inc_path = processed(ds) / "incidents.parquet"
    inc = set(pd.read_parquet(inc_path, columns=["incident_id"])["incident_id"]) if inc_path.exists() else set()
    return FactIndex(facts, ev, an, inc)


def overclaim(text: str) -> str | None:
    m = OVERCLAIM.search(NEGATED.sub("", text))
    return m.group(0) if m else None


def critic(state: AgentState) -> dict:
    ds, facts = state["dataset"], state["facts"]
    drafts = state["drafts"]
    tr = []
    try:
        idx = fact_index(ds, facts)
        by_id = {t["anomaly_id"]: t for t in facts["top_anomalies"]}
        issues, skeptic = [], list(state.get("skeptic", []))
        tested = {(s["cause"], s["effect"]): s for s in skeptic}
        refuted = {tuple(x) for x in state.get("refuted", [])}
        for sec in [s for s in SECTIONS if s in drafts]:
            for i, f in enumerate(drafts[sec]):
                problems = idx.check(f["text"], f["evidence_ids"])
                if (w := overclaim(f["text"])):
                    problems.append("overstated: " + w)
                t = by_id.get(f.get("anomaly_id"))
                if sec == "top_anomalies" and t:
                    sev = re.match(r"\s*(High|Medium|Low)\b", f["text"])
                    if sev and sev.group(1) != t["severity"]:
                        problems.append(f"severity says {sev.group(1)}, anomaly is {t['severity']}")
                    n = tools.recompute_stat(ds, t["unit_id"], "n_lines")
                    if t["baseline"] and n != t["baseline"]["n_lines"]:
                        problems.append(f"recomputed n_lines {n} != facts {t['baseline']['n_lines']}")
                if sec == "event_chains":
                    for c in f.get("claims", []):
                        key = (c.get("cause"), c.get("effect"))
                        if key not in tested and len(tested) < MAX_REFUTATIONS:
                            res = tools.refute_edge(ds, *key)
                            tested[key] = res
                            skeptic.append(res)
                            tr.append(event("critic", "refute", cause=key[0], effect=key[1], passed=res["passed"],
                                            tests=res["tests"]))
                        if key in tested and not tested[key]["passed"]:
                            refuted.add(key)
                            failed = [x["test"] for x in tested[key]["tests"] if not x["passed"]]
                            problems.append(f"refuted by the Skeptic: {key[0]} -> {key[1]} failed {', '.join(failed)}")
                if sec == "risk" and facts.get("prediction"):
                    p = facts["prediction"]
                    if ds not in LABELLED and "UNSUPERVISED" not in f["text"]:
                        problems.append("unlabelled dataset: risk text must say UNSUPERVISED")
                    if "early warning on the test split" in f["text"].lower() and not p["enough_test_episodes"] \
                            and NOT_ENOUGH not in f["text"]:
                        problems.append("fewer than 5 test episodes: must say it is not enough to judge")
                if problems:
                    issues.append({"section": sec, "index": i, "problems": problems})
        rounds = state.get("critic_rounds", 0) + 1
        verdict = "revise" if issues and rounds < 2 else "approved"
        tr.append(event("critic", "review", round=rounds, verdict=verdict, issues=issues,
                        checked=sum(len(v) for v in drafts.values()), claims_tested=len(tested),
                        claims_refuted=sorted(map(list, refuted)),
                        llm=None if state.get("no_llm") or not llm.model_name() else llm.model_name()))
        out = {"verdict": verdict, "critic_issues": issues, "critic_rounds": rounds, "skeptic": skeptic,
               "refuted": sorted(map(list, refuted)), "trace": tr}
        if verdict == "revise":                  # send each flagged section back to its owner
            secs = sorted({i["section"] for i in issues}, key=SECTIONS.index)
            owners = {SECTION_OWNER[s] for s in secs}
            out["revise_sections"] = secs
            out["done"] = [d for d in state.get("done", []) if d not in owners]
        else:
            out["done"] = state.get("done", []) + ["critic"]
        return out
    except Exception as e:                       # noqa: BLE001
        return {"error": f"critic: {e}", "trace": tr + [event("critic", "error", detail=str(e))]}


def route_after_critic(state: AgentState) -> str:
    if state.get("error"):
        return "orchestrator"
    return route(state) if state.get("verdict") == "revise" else "gate"
