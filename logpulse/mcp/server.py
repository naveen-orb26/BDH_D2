"""LogPulse MCP server (3b phase B): the same read tools the agents use, for any MCP client
(Claude Desktop, MCP Inspector, our own agents). Local stdio only; every tool takes `dataset`.
Read-only: `detect` returns the stored anomalies; it never re-runs the pipeline (single-writer rule).
Run:  .venv\\Scripts\\python -m logpulse.mcp.server"""
import contextlib
import inspect
import json
import os
import sys
import time

from mcp.server import MCPServer

from logpulse.agents import tools as T
from logpulse.common.config import DATASETS, RUNS_DIR

CALL_LOG = RUNS_DIR / "mcp_calls.jsonl"     # one line per tool call; the dashboard's MCP tab reads it

server = MCPServer("logpulse", instructions="Log intelligence tools. Every tool takes dataset = one of "
                   + ", ".join(DATASETS) + ". Links between event types 'precede and predict'; they are not proof.")


def _safe(fn, *a, **kw):
    """Plain JSON out; our code's prints go to stderr so they never corrupt the stdio protocol."""
    caller = inspect.stack()[1]
    tool, ds, t0, ok = caller.function, caller.frame.f_locals.get("dataset"), time.time(), False
    try:
        with contextlib.redirect_stdout(sys.stderr):
            out = json.loads(json.dumps(fn(*a, **kw), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        ok = True
        return out
    finally:
        with contextlib.suppress(OSError):
            RUNS_DIR.mkdir(exist_ok=True)
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "server_pid": os.getpid(), "tool": tool,
                   "dataset": ds, "ms": round(1000 * (time.time() - t0)), "ok": ok}
            with CALL_LOG.open("a", encoding="utf-8") as f:
                print(json.dumps(rec), file=f)


def _check(dataset: str):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; use one of {DATASETS}")


@server.tool()
def profile(dataset: str) -> dict:
    """Dataset profile: lines, time span, components, levels, event types, labels, parse rate."""
    _check(dataset)
    return _safe(T.profile, dataset)


@server.tool()
def detect(dataset: str, top_k: int = 10, split: str | None = None, severity: str | None = None) -> list:
    """Stored anomalies (High/Medium/Low) with detectors, score, reason and evidence IDs. Read-only."""
    _check(dataset)
    return _safe(lambda: T.get_anomalies(dataset, top_k, split, severity).to_dict("records"))


@server.tool()
def get_evidence(dataset: str, evidence_id: str) -> dict:
    """One evidence item (EV-...) and, for log-line evidence, the raw lines with line numbers."""
    _check(dataset)

    def run():
        e = T.get_evidence(dataset, evidence_id)
        if not e:
            return {"error": "unknown evidence id"}
        if e["kind"] == "log_lines":
            e["lines"] = T.get_raw_lines(dataset, evidence_id)
        return e
    return _safe(run)


@server.tool()
def explain(dataset: str, anomaly_id: str) -> dict:
    """Anomaly report: evidence, SHAP drivers and the counterfactual ('would look normal if ...')."""
    _check(dataset)
    return _safe(lambda: T.get_anomaly_report(dataset, anomaly_id).model_dump())


@server.tool()
def causal_graph(dataset: str, top_k: int = 10) -> dict:
    """Stable 'precedes and predicts' edges (Granger + bootstrap), summary counts, and the largest test
    incidents with their origin candidates (personalized PageRank)."""
    _check(dataset)

    def run():
        inc = T.list_incidents(dataset, 3, split="test")
        return {"summary": T.correlation_summary(dataset), "edges": T.causal_edges(dataset, top_k, False),
                "incidents": [{"incident_id": i, "origin_candidates": T.root_causes(dataset, i)[:3]}
                              for i in inc["incident_id"]]}
    return _safe(run)


@server.tool()
def predict(dataset: str) -> dict:
    """Latest risk (probability for labelled sets, UNSUPERVISED percentile otherwise), recommended horizon,
    episode counts and whether there are enough test episodes to judge."""
    _check(dataset)

    def run():
        p = T.prediction_summary(dataset)
        keep = ["target", "recommended_horizon_min", "recommended_by", "episode_labels", "episode_rule",
                "episodes_per_split", "test_episodes_scored", "enough_test_episodes"]
        h = str(p["recommended_horizon_min"])
        return {"risk_now": T.risk_at(dataset), **{k: p.get(k) for k in keep},
                "test_scores": p["per_horizon"][h].get("test")}
    return _safe(run)


@server.tool()
def search_runbooks(dataset: str, query: str, incident_id: str | None = None) -> dict:
    """BM25 runbook search + check that the runbook's trigger event types occur in the incident
    (default: the largest test incident). Withholds when the match is weak."""
    _check(dataset)

    def run():
        from logpulse.agents.runbooks import search_runbooks as srch
        top = T.list_incidents(dataset, 1, split="test")
        if top.empty:                                  # e.g. Proxifier has no test incident: use the largest overall
            top = T.list_incidents(dataset, 1)
        iid = incident_id or top["incident_id"].iloc[0]
        inc = T.get_incident(dataset, iid)
        types = list(inc["top_event_types"]) + [r["template_id"] for r in T.root_causes(dataset, iid)[:5]]
        names = " ".join(e["name"] or "" for e in inc["event_types"])
        m = srch(dataset, query + " " + names, types)
        out = {"incident_id": iid, "withheld": m["withheld"], "reason": m["reason"], "candidates": m["candidates"]}
        if not m["withheld"]:
            b = m["best"]["book"]
            out["runbook"] = {"id": b["id"], "title": b["title"], "actions": b["actions"],
                              "how_to_verify": b["sections"].get("How to verify", "")}
        return out
    return _safe(run)


if __name__ == "__main__":
    server.run("stdio")
