"""C2 Stable causal edges: "A precedes and predicts B" between event types of ONE dataset (design v2 §4.1).

Never "causes": a Granger edge only says past A improves the prediction of B beyond B's own past.

Steps, all on the shared time grid (timeline.py), series = log(1 + count per step):
  1. Pick N_TYPES event types (>= 20 occurrences in train+val): first those that drive incidents, then the most
     frequent ones.
  2. Conditional Granger F-test for every ordered pair, lag orders 1..3, on train+val only. Both models also get the
     lags of total log volume: without it most event types "predict" each other just because traffic goes up and
     down (OpenSSH: 148 of 380 pairs kept without the control). p = min over lag orders x 3 (Bonferroni);
     BH-FDR across all pairs, q = 0.05.
  3. Stability: repeat on N_BOOT moving-block bootstraps of the regression rows (blocks of BLOCK rows; each row keeps
     its own lags, so no fake jumps at block joins). selection = share of bootstraps in which the edge is significant.
     Keep an edge if q < 0.05 on the full data AND selection >= 0.7 AND strength (partial R2: share of B's remaining
     variance explained by A's lags) >= 0.02. With thousands of steps even tiny effects are "significant"; the
     strength bar keeps the ones that matter (OpenSSH: 158 -> 47 edges).
  4. PCMCI (tigramite, ParCorr, tau_max 3) on the same data as a confounder-aware second opinion (pcmci_agrees).
  5. Out-of-sample: fit both models on train+val, predict the TEST split; test_gain = 1 - MSE(with A) / MSE(without A).

The Granger F-test is written in numpy (fast enough for bootstraps); tests check it equals statsmodels.
Refutation tools for the Skeptic Critic (A1) are at the bottom: block_shuffle_test, common_driver_test.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from logpulse.common.config import SEED, artifacts, processed
from logpulse.ingest.store import read_table

N_TYPES = 20
N_DRIVERS = 10
LAGS = (1, 2, 3)
Q = 0.05
N_BOOT = 50
BLOCK = 50
MIN_SELECTION = 0.7
MIN_STRENGTH = 0.02
PCMCI_MAX_STEPS = 20_000     # PCMCI on the most recent train+val steps only (time budget), said in the output


# ---------------- data ----------------
def pick_types(dataset: str, grid: pd.DataFrame) -> list[str]:
    meta = json.loads((artifacts(dataset) / "grid.json").read_text())
    tracked = [t for t in meta["tracked"] if t in grid.columns]
    tv = grid[grid["split"] != "test"]
    ok = [t for t in tracked if tv[t].sum() >= 20 and tv[t].std() > 0]
    inc = read_table(dataset, "incidents")
    inc = inc[inc["split"] != "test"]
    w = {}
    for types, n in zip(inc["top_event_types"], inc["n_anomalies"]):
        for t in types:
            w[t] = w.get(t, 0) + int(n)
    drivers = [t for t in sorted(w, key=lambda t: (-w[t], t)) if t in ok][:N_DRIVERS]
    freq = sorted(ok, key=lambda t: (-int(tv[t].sum()), t))
    return list(dict.fromkeys(drivers + freq))[:N_TYPES]


def series(dataset: str):
    grid = read_table(dataset, "grid")
    types = pick_types(dataset, grid)
    X = np.log1p(grid[types].to_numpy(dtype=float))
    V = np.log1p(grid["n_lines"].to_numpy(dtype=float))      # control: total volume
    return grid, types, X, V


def lagged(x: np.ndarray, L: int) -> np.ndarray:
    """rows t = L..T-1, columns x[t-1], ..., x[t-L]"""
    T = len(x)
    return np.column_stack([x[L - k:T - k] for k in range(1, L + 1)])


# ---------------- Granger F-test ----------------
def _rss(Xd: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    r = y - Xd @ beta
    return float(r @ r)


def _restricted(b, L, z):
    y = b[L:]
    cols = [np.ones(len(y)), lagged(b, L)] + ([] if z is None else [lagged(z, L)])
    return y, np.column_stack(cols)


def granger_F(a: np.ndarray, b: np.ndarray, L: int, rows: np.ndarray | None = None, z: np.ndarray | None = None):
    """F statistic, p-value and partial R2 for 'lags of a help predict b' (given lags of b and of control z).
    With z=None this is exactly statsmodels' ssr_ftest (checked in tests)."""
    y, R = _restricted(b, L, z)
    U = np.column_stack([R, lagged(a, L)])
    if rows is not None:
        y, R, U = y[rows], R[rows], U[rows]
    rss_r, rss_u = _rss(R, y), _rss(U, y)
    dfd = len(y) - U.shape[1]
    if rss_u <= 0 or dfd <= 0:
        return 0.0, 1.0, 0.0
    F = ((rss_r - rss_u) / L) / (rss_u / dfd)
    return F, float(stats.f.sf(F, L, dfd)), (rss_r - rss_u) / rss_r if rss_r > 0 else 0.0


def pair_test(a, b, rows=None, z=None):
    """min-p over lag orders (Bonferroni x len(LAGS)); returns (p, best_lag, partial_r2, F)."""
    best = (1.0, LAGS[0], 0.0, 0.0)
    for L in LAGS:
        F, p, r2 = granger_F(a, b, L, None if rows is None else rows[rows < len(b) - L], z)
        if p < best[0]:
            best = (p, L, r2, F)
    return min(1.0, best[0] * len(LAGS)), best[1], best[2], best[3]


def all_pairs(X: np.ndarray, V: np.ndarray, w: np.ndarray | None = None):
    """Granger test for ALL ordered pairs at once (same maths as granger_F, much faster).

    Per lag order L: build one design D = [1, lags of V, lags of every type] on the time rows t = max(LAGS)..T-1,
    its weighted cross-products G = D'WD and C = D'WY once, then each restricted/unrestricted model is a small
    linear system on a sub-block of G. w = how often each row was drawn (bootstrap) or None (= all ones).
    Returns arrays over (cause i, effect j): p (min over lag orders, Bonferroni), best lag, partial R2, F.
    """
    T, K = X.shape
    Lm = max(LAGS)
    Y = X[Lm:]
    W = np.ones(len(Y)) if w is None else w.astype(float)
    n = W.sum()
    yy = (Y * Y * W[:, None]).sum(axis=0)
    best_p = np.ones((K, K)); best_L = np.full((K, K), LAGS[0]); best_r2 = np.zeros((K, K)); best_F = np.zeros((K, K))

    def rss(G, c, y2, idx):
        beta = np.linalg.lstsq(G[np.ix_(idx, idx)], c[idx], rcond=None)[0]
        return max(float(y2 - c[idx] @ beta), 0.0)

    for L in LAGS:
        lag = lambda x: np.column_stack([x[Lm - k:T - k] for k in range(1, L + 1)])
        D = np.column_stack([np.ones(len(Y)), lag(V)] + [lag(X[:, k]) for k in range(K)])
        G = D.T @ (D * W[:, None])
        C = D.T @ (Y * W[:, None])
        cols = lambda k: list(range(1 + L + k * L, 1 + L + (k + 1) * L))
        base = list(range(1 + L))
        dfd = n - (1 + L + 2 * L)
        for j in range(K):
            r_idx = base + cols(j)
            rss_r = rss(G, C[:, j], yy[j], r_idx)
            for i in range(K):
                if i == j:
                    continue
                rss_u = rss(G, C[:, j], yy[j], r_idx + cols(i))
                if rss_u <= 0 or rss_r <= 0:
                    continue
                F = ((rss_r - rss_u) / L) / (rss_u / dfd)
                pv = float(stats.f.sf(F, L, dfd))
                if pv < best_p[i, j]:
                    best_p[i, j], best_L[i, j], best_r2[i, j], best_F[i, j] = pv, L, (rss_r - rss_u) / rss_r, F
    return np.minimum(1.0, best_p * len(LAGS)), best_L, best_r2, best_F


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[i] * n / rank)
        adj[i] = prev
    return adj


def block_rows(n: int, rng) -> np.ndarray:
    starts = rng.integers(0, n - BLOCK, size=n // BLOCK + 1)
    return np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]


def out_of_sample_gain(a, b, L, n_fit: int, z=None) -> float:
    y, R = _restricted(b, L, z)
    U = np.column_stack([R, lagged(a, L)])
    fit, tst = slice(0, n_fit - L), slice(n_fit - L, None)
    if len(y[tst]) < 10:
        return float("nan")
    br, *_ = np.linalg.lstsq(R[fit], y[fit], rcond=None)
    bu, *_ = np.linalg.lstsq(U[fit], y[fit], rcond=None)
    mse_r = np.mean((y[tst] - R[tst] @ br) ** 2)
    mse_u = np.mean((y[tst] - U[tst] @ bu) ** 2)
    return float(1 - mse_u / mse_r) if mse_r > 0 else 0.0


def run_pcmci(X: np.ndarray) -> np.ndarray:
    """returns p[i, j] = min p-value over lags 1..3 of link i -> j (FDR-corrected by tigramite)."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    df = pp.DataFrame(X)
    pc = PCMCI(dataframe=df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pc.run_pcmci(tau_min=1, tau_max=max(LAGS), pc_alpha=Q)
    q = pc.get_corrected_pvalues(p_matrix=res["p_matrix"], fdr_method="fdr_bh")
    return q[:, :, 1:].min(axis=2)


# ---------------- build ----------------
def build_edges(dataset: str) -> pd.DataFrame:
    t0 = time.time()
    grid, types, X, V = series(dataset)
    n_fit = int((grid["split"] != "test").sum())
    Xf, Vf = X[:n_fit], V[:n_fit]
    pairs = [(i, j) for i in range(len(types)) for j in range(len(types)) if i != j]
    P, Lb, R2, Fs = all_pairs(Xf, Vf)
    full = np.array([(P[i, j], Lb[i, j], R2[i, j], Fs[i, j]) for i, j in pairs])
    q_full = bh(full[:, 0])

    rng = np.random.default_rng(SEED)
    hits = np.zeros(len(pairs))
    n_rows = n_fit - max(LAGS)
    for _ in range(N_BOOT):
        w = np.bincount(block_rows(n_rows, rng), minlength=n_rows)
        Pb = all_pairs(Xf, Vf, w)[0]
        p = np.array([Pb[i, j] for i, j in pairs])
        hits += bh(p) < Q
    selection = hits / N_BOOT

    pc_steps = min(n_fit, PCMCI_MAX_STEPS)
    try:
        pq = run_pcmci(np.column_stack([Xf, Vf])[n_fit - pc_steps:])
        pc_ok = np.array([pq[i, j] < Q for i, j in pairs])
        pc_note = f"PCMCI ParCorr on the last {pc_steps:,} train+val steps"
    except Exception as e:                     # PCMCI is a second opinion; never block the pipeline
        pc_ok, pc_note = np.full(len(pairs), np.nan), f"PCMCI failed: {e}"

    tpl = read_table(dataset, "templates", columns=["template_id", "name"]).set_index("template_id")["name"]
    g = int((grid["start"].iloc[1] - grid["start"].iloc[0]).total_seconds())
    rows = []
    for k, (i, j) in enumerate(pairs):
        p, L, r2, F = full[k]
        L = int(L)
        rows.append({"cause": types[i], "effect": types[j], "cause_name": tpl.get(types[i], ""),
                     "effect_name": tpl.get(types[j], ""), "lag_steps": L, "lag_s": L * g,
                     "F": round(F, 3), "p": p, "q": q_full[k], "strength": round(r2, 5),
                     "selection": round(selection[k], 2), "pcmci_agrees": pc_ok[k],
                     "test_gain": round(out_of_sample_gain(X[:, i], X[:, j], L, n_fit, V), 5)})
    ed = pd.DataFrame(rows)
    ed["kept"] = (ed["q"] < Q) & (ed["selection"] >= MIN_SELECTION) & (ed["strength"] >= MIN_STRENGTH)
    ed["confirmed_on_test"] = ed["kept"] & (ed["test_gain"] > 0)
    ed["method"] = "granger"
    ed = ed.sort_values(["kept", "strength"], ascending=[False, False]).reset_index(drop=True)
    ed.to_parquet(processed(dataset) / "causal_edges.parquet", index=False)
    kept = ed[ed["kept"]]
    meta = {"types": types, "grid_s": g, "fit_steps": n_fit, "test_steps": len(X) - n_fit, "pairs_tested": len(pairs),
            "significant_full": int((ed["q"] < Q).sum()), "kept_stable": int(len(kept)),
            "kept_and_pcmci": int((kept["pcmci_agrees"] == True).sum()),
            "kept_and_test_confirmed": int(kept["confirmed_on_test"].sum()), "pcmci": pc_note,
            "settings": {"lags": LAGS, "q": Q, "n_boot": N_BOOT, "block": BLOCK, "min_selection": MIN_SELECTION, "min_strength": MIN_STRENGTH},
            "seconds": round(time.time() - t0, 1)}
    (artifacts(dataset) / "causal.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[{dataset}] causal: {len(pairs)} pairs of {len(types)} event types on {n_fit:,} train+val steps of {g} s; "
          f"significant {meta['significant_full']}, stable (>= {MIN_SELECTION:.0%} of {N_BOOT} bootstraps) "
          f"{meta['kept_stable']} (also strength >= {MIN_STRENGTH}), of which PCMCI agrees {meta['kept_and_pcmci']}, test-confirmed "
          f"{meta['kept_and_test_confirmed']} ({meta['seconds']} s)")
    return ed


# ---------------- refutation tools (A1 Skeptic Critic) ----------------
def _xy(dataset: str):
    grid, types, X, V = series(dataset)
    n_fit = int((grid["split"] != "test").sum())
    col = {t: k for k, t in enumerate(types)}
    return X[:n_fit], V[:n_fit], col, types


def block_shuffle_test(dataset: str, cause: str, effect: str, n: int = 100) -> dict:
    """Shuffle the cause series in blocks (keeps its burst shape, breaks its timing). The real edge must beat 95%."""
    Xf, Vf, col, _ = _xy(dataset)
    a, b = Xf[:, col[cause]], Xf[:, col[effect]]
    p, L, _, F = pair_test(a, b, z=Vf)
    rng = np.random.default_rng(SEED)
    nb = len(a) // BLOCK
    blocks = a[:nb * BLOCK].reshape(nb, BLOCK)
    beat = 0
    for _ in range(n):
        sh = np.concatenate([blocks[rng.permutation(nb)].ravel(), a[nb * BLOCK:]])
        if granger_F(sh, b, int(L), z=Vf)[0] >= F:
            beat += 1
    p_perm = (beat + 1) / (n + 1)
    return {"test": "block_shuffle", "cause": cause, "effect": effect, "F": round(F, 3), "p_perm": round(p_perm, 3),
            "passed": p_perm < 0.05}


def common_driver_test(dataset: str, cause: str, effect: str) -> dict:
    """Does cause -> effect survive when the strongest OTHER predictor of effect is added to both models?"""
    Xf, Vf, col, types = _xy(dataset)
    b = Xf[:, col[effect]]
    others = [t for t in types if t not in (cause, effect)]
    driver = max(others, key=lambda t: (pair_test(Xf[:, col[t]], b, z=Vf)[2], t))
    L = max(LAGS)
    y, R = _restricted(b, L, Vf)
    R = np.column_stack([R, lagged(Xf[:, col[driver]], L)])
    U = np.column_stack([R, lagged(Xf[:, col[cause]], L)])
    rss_r, rss_u = _rss(R, y), _rss(U, y)
    dfd = len(y) - U.shape[1]
    F = ((rss_r - rss_u) / L) / (rss_u / dfd)
    p = float(stats.f.sf(F, L, dfd))
    return {"test": "common_driver", "cause": cause, "effect": effect, "driver": driver, "p": p, "passed": p < Q}
