"""C3 Hawkes excitation: does A *trigger* B, or does B just burst by itself? (design v2 §4.1)

Discrete-time multivariate Hawkes model on the shared time grid (same event types as causal.py):
    rate_B(t) = mu_B + sum_A alpha[A, B] * x_A(t)
    x_A(t)    = (1 - d) * n_A(t-1) + d * x_A(t-1),   d = exp(-ln2 / half_life)    (decaying memory of past A events)
The kernel sums to 1, so alpha[A, B] reads as "each A event is followed by alpha extra B events" (branching ratio).
alpha[B, B] is B's self-excitation (bursts feeding themselves), mu_B its background rate.

Fit: EM for a Poisson process (multiplicative updates keep every rate >= 0), numpy only.
  E-step: share of each B event explained by background / by each A:  mu/rate, alpha*x_A/rate
  M-step: mu = sum(n_B * share_bg) / T ;  alpha[A,B] = sum(n_B * share_A) / sum(x_A)
Half-life chosen from HALF_LIVES (in steps) by the Poisson log-likelihood on the validation split (fit on train),
then refit on train+val. An "excites" edge needs share >= MIN_SHARE: at least 5% of B's events attributed to A.
"""
import json

import numpy as np
import pandas as pd

from logpulse.common.config import artifacts, processed
from logpulse.ingest.store import read_table
from logpulse.xai.causal import pick_types

HALF_LIVES = [0.5, 1, 2, 4, 8]
N_ITER = 200
MIN_SHARE = 0.05
EPS = 1e-9


def memory(N: np.ndarray, half_life: float) -> np.ndarray:
    d = np.exp(-np.log(2) / half_life)
    X = np.zeros_like(N)
    for t in range(1, len(N)):
        X[t] = (1 - d) * N[t - 1] + d * X[t - 1]
    return X


def fit_em(N: np.ndarray, X: np.ndarray, n_iter: int = N_ITER):
    T, K = N.shape
    mu = N.mean(axis=0) / 2 + EPS
    A = np.full((K, K), 0.1)
    sx = X.sum(axis=0) + EPS
    for _ in range(n_iter):
        lam = mu + X @ A + EPS                       # T x K
        R = N / lam                                  # n_B(t) / rate_B(t)
        mu = mu * R.sum(axis=0) / T
        A = A * (X.T @ R) / sx[:, None]
    return mu, A


def loglik(N, X, mu, A) -> float:
    lam = mu + X @ A + EPS
    return float((N * np.log(lam) - lam).sum())


def build_hawkes(dataset: str) -> pd.DataFrame:
    grid = read_table(dataset, "grid")
    types = pick_types(dataset, grid)
    g = int((grid["start"].iloc[1] - grid["start"].iloc[0]).total_seconds())
    N = grid[types].to_numpy(dtype=float)
    tr, va = (grid["split"] == "train").to_numpy(), (grid["split"] == "val").to_numpy()
    fit_rows = tr | va

    scores = {}
    for h in HALF_LIVES:
        X = memory(N, h)
        mu, A = fit_em(N[tr], X[tr])
        scores[h] = loglik(N[va], X[va], mu, A)
    h = max(HALF_LIVES, key=lambda k: (scores[k], -k))
    X = memory(N, h)
    mu, A = fit_em(N[fit_rows], X[fit_rows])

    lam = mu + X[fit_rows] @ A + EPS
    Nf = N[fit_rows]
    total = Nf.sum(axis=0) + EPS
    share = (X[fit_rows][:, :, None] * A[None, :, :] * (Nf / lam)[:, None, :]).sum(axis=0) / total   # [A, B]
    bg_share = (mu * (Nf / lam)).sum(axis=0) / total

    tpl = read_table(dataset, "templates", columns=["template_id", "name"]).set_index("template_id")["name"]
    rows = []
    for i, a in enumerate(types):
        for j, b in enumerate(types):
            rows.append({"cause": a, "effect": b, "cause_name": tpl.get(a, ""), "effect_name": tpl.get(b, ""),
                         "alpha": round(float(A[i, j]), 5), "share": round(float(share[i, j]), 4),
                         "self": i == j, "half_life_s": h * g})
    hk = pd.DataFrame(rows)
    hk["kept"] = (~hk["self"]) & (hk["share"] >= MIN_SHARE)
    hk["method"] = "hawkes"
    hk = hk.sort_values(["kept", "share"], ascending=[False, False]).reset_index(drop=True)
    hk.to_parquet(processed(dataset) / "hawkes_edges.parquet", index=False)
    per_type = pd.DataFrame({"template_id": types, "background_share": np.round(bg_share, 4),
                             "self_share": np.round(np.diag(share), 4), "mu_per_step": np.round(mu, 4)})
    meta = {"half_life_steps": h, "half_life_s": h * g, "val_loglik": {str(k): round(v, 1) for k, v in scores.items()},
            "kept_edges": int(hk["kept"].sum()), "per_type": per_type.to_dict("records"),
            "rule": f"edge kept if >= {MIN_SHARE:.0%} of the effect's events are attributed to the cause"}
    (artifacts(dataset) / "hawkes.json").write_text(json.dumps(meta, indent=2))
    selfy = per_type.sort_values("self_share", ascending=False).head(3)
    print(f"[{dataset}] hawkes: half-life {h} steps ({h * g} s, picked on val log-likelihood); "
          f"{meta['kept_edges']} triggering edges (share >= {MIN_SHARE:.0%}); most self-exciting: "
          + ", ".join(f"{r.template_id} {r.self_share:.0%}" for r in selfy.itertuples()))
    return hk
