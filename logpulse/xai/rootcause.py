"""C4 Root-cause ranking: personalized PageRank on the reversed edge graph (design v2 §4.1).

Why not out-degree: an event type that "precedes and predicts" many others is a hub, not the cause of THIS incident.
The random walk (as in microservice root-cause analysis) starts at the incident's own event types, walks backwards
along the edges (effect -> cause, weighted by edge strength) and restarts at the incident with probability 1 - DAMPING.
Event types where the walk spends most time are the best root-cause candidates for this incident.

Edges used: Granger edges kept by causal.py + Hawkes "excites" edges (weights scaled to 0..1 per method, then summed).
"""
import numpy as np
import pandas as pd

DAMPING = 0.85
N_ITER = 100


def edge_weights(granger: pd.DataFrame, hawkes: pd.DataFrame) -> pd.DataFrame:
    parts = []
    g = granger[granger["kept"]]
    if len(g):
        parts.append(g.assign(w=g["strength"] / g["strength"].max())[["cause", "effect", "w"]])
    h = hawkes[hawkes["kept"]]
    if len(h):
        parts.append(h.assign(w=h["share"] / h["share"].max())[["cause", "effect", "w"]])
    if not parts:
        return pd.DataFrame(columns=["cause", "effect", "w"])
    return pd.concat(parts).groupby(["cause", "effect"], as_index=False)["w"].sum()


def personalized_pagerank(edges: pd.DataFrame, seeds: dict[str, float]) -> pd.Series:
    nodes = sorted(set(edges["cause"]) | set(edges["effect"]) | set(seeds))
    ix = {n: k for k, n in enumerate(nodes)}
    n = len(nodes)
    M = np.zeros((n, n))                       # M[effect, cause] = weight: walk goes effect -> cause
    for r in edges.itertuples():
        M[ix[r.effect], ix[r.cause]] += r.w
    out = M.sum(axis=1, keepdims=True)
    P = np.divide(M, out, out=np.zeros_like(M), where=out > 0)
    s = np.array([seeds.get(x, 0.0) for x in nodes])
    s = s / s.sum()
    r = s.copy()
    for _ in range(N_ITER):
        dangling = r[out[:, 0] == 0].sum()     # nodes with no known cause send the walk back to the incident
        r = DAMPING * (r @ P) + (DAMPING * dangling + 1 - DAMPING) * s
    return pd.Series(r, index=nodes).sort_values(ascending=False)


def rank_incident(edges: pd.DataFrame, incident_types: list[str], top: int = 3) -> list[dict]:
    """incident_types are ordered (most common first); seed weight 1, 1/2, 1/3, ..."""
    seeds = {t: 1.0 / (k + 1) for k, t in enumerate(incident_types)}
    if edges.empty or not (set(seeds) & (set(edges["cause"]) | set(edges["effect"]))):
        return []
    pr = personalized_pagerank(edges, seeds)
    return [{"template_id": t, "score": round(float(v), 4), "in_incident": t in seeds}
            for t, v in pr.head(top).items()]
