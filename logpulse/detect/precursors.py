"""P4 Precursor signatures + CUSUM -> unsupervised risk (design v2 §4.1). Works on all 6 datasets.

Precursors (learnt on the fit steps = train, so validation stays clean for thresholds; see
episodes.fit_and_calibration for datasets whose val split is tiny):
  for every tracked event type: p_pre  = share of failure episodes with that type present in the H steps before
                                 p_norm = share of normal H-step windows (no failure within H steps) with it present
  lift = p_pre / p_norm. A signature needs support >= MIN_SUPPORT episodes and lift >= MIN_LIFT; top MAX_SIGS kept.
  precursor_score(t) = sum over signatures present in the last H steps of log(lift).
CUSUM on the Day 1 flag count (High+Medium per step), standardised on train:
  S(t) = max(0, S(t-1) + z(t) - K),  K = 0.5     (rises when flags keep coming more often than normal)
Unsupervised risk(t) = mean of the two empirical percentiles, measured against the CALIBRATION steps (0..1).
Levels: High if risk >= calibration 99th percentile, Medium if >= 95th (1% / 5% of calibration steps alarmed by
construction). If fewer than MIN_SUPPORT episodes exist, no signature can be learnt and risk = CUSUM only (said). Always labelled "unsupervised risk": it is not a probability.
"""
import json

import numpy as np
import pandas as pd

from logpulse.common.config import artifacts
from logpulse.detect.episodes import failure_steps, fit_and_calibration
from logpulse.eval.early_warning import episodes

MIN_SUPPORT = 5
MIN_LIFT = 2.0
MAX_SIGS = 10
K = 0.5


def rolling_present(counts: np.ndarray, H: int) -> np.ndarray:
    """present[t, k] = type k seen in steps t-H+1..t"""
    c = np.cumsum(np.vstack([np.zeros((1, counts.shape[1])), counts > 0]), axis=0)
    lo = np.maximum(np.arange(1, len(counts) + 1) - H, 0)
    return (c[1:] - c[lo]) > 0


def learn_signatures(grid: pd.DataFrame, fail: np.ndarray, types: list[str], H: int, fit_mask: np.ndarray) -> pd.DataFrame:
    C = grid[types].to_numpy()
    pres = rolling_present(C, H)
    starts = [s for s in episodes(fail) if s >= H and fit_mask[s]]
    pre = np.array([pres[s - 1] for s in starts]) if starts else np.zeros((0, len(types)), bool)
    upcoming = np.zeros(len(fail), bool)
    for s in episodes(fail):
        upcoming[max(0, s - H):s + 1] = True
    norm_t = [t for t in range(H, len(fail), H) if fit_mask[t] and not upcoming[t] and not fail[t - H:t + 1].any()]
    norm = pres[norm_t] if norm_t else np.zeros((0, len(types)), bool)
    p_pre = pre.mean(axis=0) if len(pre) else np.zeros(len(types))
    p_norm = np.maximum(norm.mean(axis=0) if len(norm) else np.zeros(len(types)), 1 / max(len(norm), 1))
    sig = pd.DataFrame({"template_id": types, "support": pre.sum(axis=0).astype(int), "p_pre": p_pre.round(3),
                        "p_normal": p_norm.round(3), "lift": (p_pre / p_norm).round(2)})
    sig = sig[(sig["support"] >= MIN_SUPPORT) & (sig["lift"] >= MIN_LIFT)]
    sig = sig.sort_values(["lift", "support", "template_id"], ascending=[False, False, True]).head(MAX_SIGS)
    sig.attrs.update(n_episodes=len(starts), n_normal_windows=len(norm_t))
    return sig.reset_index(drop=True)


def cusum(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    mu, sd = x[train].mean(), x[train].std() or 1.0
    z = (x - mu) / sd
    S = np.zeros(len(x))
    for t in range(1, len(x)):
        S[t] = max(0.0, S[t - 1] + z[t] - K)
    return S


def pct_of(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    ref = np.sort(ref)
    return np.searchsorted(ref, x, side="right") / max(len(ref), 1)


def unsupervised_risk(dataset: str, grid: pd.DataFrame, H: int, target=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """target = (fail, label_kind, rule) to learn precursors of another episode definition (e.g. major only)."""
    fail, label_kind, rule = target or failure_steps(dataset, grid)
    types = json.loads((artifacts(dataset) / "grid.json").read_text())["tracked"]
    train, val, cal_rule = fit_and_calibration(grid)
    sig = learn_signatures(grid, fail, types, H, train)
    if len(sig):
        pres = rolling_present(grid[list(sig["template_id"])].to_numpy(), H)
        pscore = pres.astype(float) @ np.log(sig["lift"].to_numpy())
    else:
        pscore = np.zeros(len(grid))
    S = cusum((grid["n_high"] + grid["n_medium"]).to_numpy(dtype=float), train)
    risk = (pct_of(pscore[val], pscore) + pct_of(S[val], S)) / 2
    hi, med = np.quantile(risk[val], 0.99), np.quantile(risk[val], 0.95)
    level = np.where(risk >= hi, "High", np.where(risk >= med, "Medium", "Low"))
    out = pd.DataFrame({"precursor_score": pscore.round(4), "cusum": S.round(3), "unsup_risk": risk.round(4),
                        "unsup_level": level})
    n_ep = sig.attrs.get("n_episodes", 0)
    meta = {"signatures": sig.to_dict("records"), "calibration": cal_rule,
            "risk_inputs": "precursors + CUSUM" if len(sig) else
                           f"CUSUM only ({n_ep} fit episodes; a signature needs >= {MIN_SUPPORT})", "episodes_used": sig.attrs.get("n_episodes", 0),
            "normal_windows": sig.attrs.get("n_normal_windows", 0), "episode_labels": label_kind,
            "episode_rule": rule, "thresholds": {"High": round(float(hi), 4), "Medium": round(float(med), 4)},
            "rule": f"precursors on fit steps (support >= {MIN_SUPPORT}, lift >= {MIN_LIFT}); CUSUM K={K}; "
                    "risk = mean percentile vs calibration steps; High >= p99, Medium >= p95"}
    return out, sig, meta
