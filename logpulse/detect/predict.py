"""P1-P3 Prediction: discrete-time hazard model, walk-forward retraining + drift, conformal alarm levels (§4.1).

P1 Hazard model (labelled datasets: HDFS, BGL). One LightGBM on rows (t, k), k = 1..H:
     label = 1 if a failure episode starts exactly k steps after t (rows stop at the first start: survival data).
   Features at t use only steps <= t. P(failure within h) = 1 - prod_{k<=h} (1 - hazard(t, k)), for h = 15/30/60 min.
   One model gives every horizon and P(60 min) >= P(30 min) >= P(15 min) by construction.
P3 Calibration + conformal levels: isotonic calibration of P(within h) on the VALIDATION split (shown to people);
   alarm thresholds = 99th / 95th percentile of the RAW model score on validation steps with NO failure within h ->
   High / Medium (raw scores have no ties; isotonic plateaus made the two thresholds equal). Under no drift, at
   most ~1% / ~5% of no-failure steps get a High / Medium alarm. The test false-alarm share is printed beside it.
P2 Walk-forward: the test split is cut into N_FOLDS blocks; for each block the model is retrained on everything before
   it (calibrated on the most recent quarter of that history). Population stability index (PSI) per feature,
   train vs each test block, shows the drift that makes this necessary (PSI > 0.25 = drifted).
Unlabelled datasets get the precursor/CUSUM unsupervised risk (precursors.py) and no hazard model.
Every method is scored per episode (eval/early_warning.py) next to persistence and chance baselines.
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression

from logpulse.common.config import LABELLED, SEED, artifacts, processed
from logpulse.detect.episodes import MAJOR_MIN_STEPS, failure_steps, fit_and_calibration, major_only
from logpulse.detect.precursors import unsupervised_risk
from logpulse.eval.early_warning import compare, episodes
from logpulse.ingest.store import read_table
from logpulse.xai.causal import pick_types

HORIZONS_MIN = [15, 30, 60]
N_FOLDS = 4
PSI_DRIFT = 0.25


# ---------------- features ----------------
def features(grid: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    cols = types + ["n_lines", "n_error", "n_high", "n_medium"]
    X = {}
    for c in cols:
        x = grid[c].astype(float)
        X[f"{c}"] = np.log1p(x)
        X[f"{c}_sum3"] = np.log1p(x.rolling(3, min_periods=1).sum())
        X[f"{c}_sum12"] = np.log1p(x.rolling(12, min_periods=1).sum())
    flag = (grid["n_high"] > 0).to_numpy()
    last, since = -10_000, np.zeros(len(grid))
    for t in range(len(grid)):
        if flag[t]:
            last = t
        since[t] = min(t - last, 1000)
    X["steps_since_high_flag"] = since
    return pd.DataFrame(X)


def steps_to_next_start(fail: np.ndarray) -> np.ndarray:
    nxt = np.full(len(fail), 10**9)
    st = set(episodes(fail).tolist())
    upcoming = 10**9
    for t in range(len(fail) - 1, -1, -1):
        nxt[t] = upcoming - t
        if t in st:
            upcoming = t
    return nxt


def hazard_rows(F: pd.DataFrame, fail: np.ndarray, H: int, t_idx: np.ndarray, t_max: int):
    """(t, k) rows for t in t_idx (not failing at t), only while t + k <= t_max (labels known)."""
    dist = steps_to_next_start(fail)
    Xs, ys = [], []
    t_idx = t_idx[~fail[t_idx]]
    for k in range(1, H + 1):
        sel = t_idx[(dist[t_idx] >= k) & (t_idx + k <= t_max)]
        Xk = F.iloc[sel].copy()
        Xk["k"] = k
        Xs.append(Xk)
        ys.append((dist[sel] == k).astype(int))
    return pd.concat(Xs), np.concatenate(ys)


def fit_hazard(X: pd.DataFrame, y: np.ndarray):
    if y.sum() == 0:
        return None
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           random_state=SEED, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
    return m.fit(X, y)


def within(model, F: pd.DataFrame, H: int, h_steps: list[int]) -> np.ndarray:
    """P(failure starts within h) for every step and every h in h_steps -> array (T, len(h_steps))."""
    surv = np.ones(len(F))
    out = np.zeros((len(F), len(h_steps)))
    for k in range(1, H + 1):
        Xk = F.copy()
        Xk["k"] = k
        surv *= 1 - model.predict_proba(Xk)[:, 1]
        for j, h in enumerate(h_steps):
            if k == h:
                out[:, j] = 1 - surv
    return out


def upcoming_within(fail: np.ndarray, h: int) -> np.ndarray:
    dist = steps_to_next_start(fail)
    return dist <= h


def calibrate(P: np.ndarray, fail: np.ndarray, h_steps: list[int], cal: np.ndarray):
    """isotonic per horizon + conformal thresholds on the calibration steps."""
    out = {}
    for j, h in enumerate(h_steps):
        y = upcoming_within(fail, h)
        m = cal & ~fail
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(P[m, j], y[m])
        s = P[m & ~y, j]
        out[h] = {"iso": iso, "High": float(np.quantile(s, 0.99)), "Medium": float(np.quantile(s, 0.95))}
    return out


def apply_cal(P, cals, h_steps):
    Pc = np.column_stack([cals[h]["iso"].predict(P[:, j]) for j, h in enumerate(h_steps)])
    return np.maximum.accumulate(Pc, axis=1)          # keep P(60) >= P(30) >= P(15) after calibration


def levels(P, cals, h_steps):
    """P = RAW scores (not calibrated)."""
    out = {}
    for j, h in enumerate(h_steps):
        hi, med = cals[h]["High"], cals[h]["Medium"]
        out[h] = np.where(P[:, j] >= hi, "High", np.where(P[:, j] >= med, "Medium", "Low"))
    return out


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    q = np.histogram(cur, edges)[0] / max(len(cur), 1) + 1e-4
    return float(((p - q) * np.log(p / q)).sum())


# ---------------- main ----------------
TARGETS = {"all": "", "major": "_major"}       # target name -> file suffix


def run_prediction(dataset: str, target: str = "all") -> dict:
    """target 'all' = every failure episode; 'major' = episodes of >= MAJOR_MIN_STEPS steps (labelled windows only)."""
    sfx = TARGETS[target]
    t0 = time.time()
    grid = read_table(dataset, "grid")
    g = int((grid["start"].iloc[1] - grid["start"].iloc[0]).total_seconds())
    h_steps = [max(1, m * 60 // g) for m in HORIZONS_MIN]
    H = max(h_steps)
    split = grid["split"].to_numpy()
    te = split == "test"
    tr, va, cal_rule = fit_and_calibration(grid)      # va = calibration steps (val, or val + end of train if val is tiny)
    fail, label_kind, rule = failure_steps(dataset, grid)
    if target == "major":
        fail = major_only(fail)
        rule += f"; MAJOR only: >= {MAJOR_MIN_STEPS} failing steps ({MAJOR_MIN_STEPS * g // 60} min or more)"
    out = grid[["step", "start", "split"]].copy()
    out["fail"] = fail

    ur, sig, umeta = unsupervised_risk(dataset, grid, H, (fail, label_kind, rule))
    out = pd.concat([out, ur], axis=1)
    persistence = (grid["n_high"] > 0).to_numpy()
    res = {"dataset": dataset, "target": target, "grid_s": g, "horizons_min": HORIZONS_MIN, "horizon_steps": h_steps,
           "episode_labels": label_kind, "episode_rule": rule, "calibration": cal_rule,
           "episodes_per_split": {s: int(sum(1 for e in episodes(fail) if split[e] == s)) for s in ["train", "val", "test"]},
           "unsupervised": umeta}

    alarms_test = {"unsupervised risk (Medium+)": ur["unsup_level"].isin(["High", "Medium"]).to_numpy(),
                   "persistence (Day 1 High flag)": persistence}
    if dataset in LABELLED:
        types = pick_types(dataset, grid)
        F = features(grid, types)
        idx = np.arange(len(grid))
        # ---- frozen: train only, calibrated on val ----
        Xtr, ytr = hazard_rows(F, fail, H, idx[tr], int(idx[tr].max()))
        frozen = fit_hazard(Xtr, ytr)
        P = within(frozen, F, H, h_steps)
        cals = calibrate(P, fail, h_steps, va)
        Pc = apply_cal(P, cals, h_steps)
        lv = levels(P, cals, h_steps)
        # ---- walk-forward over the test split ----
        test_idx = idx[te]
        folds = np.array_split(test_idx, N_FOLDS)
        Pw = Pc.copy()
        lw = {h: lv[h].copy() for h in h_steps}
        psi_rows = []
        k1 = F.copy()
        for f, fold in enumerate(folds):
            a = int(fold[0])
            hist = idx[:a]
            cal_n = max(len(hist) // 4, 10 * H)
            fit_idx, cal_mask = hist[:-cal_n], np.zeros(len(grid), bool)
            cal_mask[hist[-cal_n:]] = True
            Xf, yf = hazard_rows(F, fail, H, fit_idx, int(fit_idx.max()))
            m = fit_hazard(Xf, yf)
            if m is None:
                continue
            Pf = within(m, F.iloc[hist[-cal_n]:int(fold[-1]) + 1], H, h_steps)
            Pfull = np.zeros_like(P)
            Pfull[hist[-cal_n]:int(fold[-1]) + 1] = Pf
            cf = calibrate(Pfull, fail, h_steps, cal_mask)
            Pfc = apply_cal(Pfull, cf, h_steps)
            lf = levels(Pfull, cf, h_steps)
            Pw[fold] = Pfc[fold]
            for h in h_steps:
                lw[h][fold] = lf[h][fold]
            drift = {c: psi(k1.loc[tr, c].to_numpy(), k1.iloc[fold][c].to_numpy()) for c in k1.columns}
            d = pd.Series(drift).sort_values(ascending=False)
            psi_rows.append({"fold": f + 1, "start": str(grid.at[a, "start"]), "median_psi": round(float(d.median()), 3),
                             "share_drifted": round(float((d > PSI_DRIFT).mean()), 3),
                             "top_drifted": [f"{k} {v:.2f}" for k, v in d.head(3).items()]})
        # ---- per-horizon scores ----
        per_h = {}
        for j, h in enumerate(h_steps):
            hm = HORIZONS_MIN[j]
            out[f"p{hm}"] = Pc[:, j].round(4)
            out[f"level{hm}"] = lv[h]
            out.loc[te, f"p{hm}"] = Pw[te, j].round(4)
            out.loc[te, f"level{hm}"] = lw[h][te]
            al_f = np.isin(lv[h], ["High", "Medium"])
            al_w = np.isin(lw[h], ["High", "Medium"])
            neg_te = te & ~fail & ~upcoming_within(fail, h)
            per_h[hm] = {
                "val": compare({"hazard": al_f}, fail, h, g, va).iloc[0].to_dict(),
                "test": compare({"hazard frozen (train only)": al_f, "hazard walk-forward": al_w,
                                 **alarms_test}, fail, h, g, te).to_dict("index"),
                "thresholds": {"High": round(cals[h]["High"], 4), "Medium": round(cals[h]["Medium"], 4)},
                "conformal_target_far": {"High": 0.01, "Medium": 0.05},
                "test_far_frozen": {"High": round(float((lv[h][neg_te] == "High").mean()), 4),
                                    "Medium+": round(float(np.isin(lv[h][neg_te], ["High", "Medium"]).mean()), 4)},
                "test_far_walk_forward": {"High": round(float((lw[h][neg_te] == "High").mean()), 4),
                                          "Medium+": round(float(np.isin(lw[h][neg_te], ["High", "Medium"]).mean()), 4)},
            }
        lift = {hm: per_h[hm]["val"].get("lift_vs_chance") or 0 for hm in HORIZONS_MIN}
        rec = max(HORIZONS_MIN, key=lambda hm: (lift[hm], -hm))
        res.update({"per_horizon": per_h, "recommended_horizon_min": rec,
                    "recommended_by": "highest validation lift over chance (episode level)", "drift": psi_rows})
        out["risk"] = out[f"p{rec}"]
        out["level"] = out[f"level{rec}"]
        out["risk_kind"] = "probability (hazard model, calibrated)"
        # ---- SHAP: drivers of the near-term hazard for the strongest test alarms ----
        top = out[te & ~fail].sort_values(["risk", "step"], ascending=[False, True]).head(20)["step"].to_numpy()
        Xk = F.iloc[top].copy()
        Xk["k"] = 1
        sv = shap.TreeExplainer(frozen).shap_values(Xk)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        sv = sv[:, :, 1] if sv.ndim == 3 else sv
        drivers = []
        for r, t in enumerate(top):
            s = pd.Series(sv[r], index=Xk.columns).drop("k").sort_values(ascending=False).head(3)
            drivers.append({"step": int(t), "start": str(grid.at[t, "start"]), "risk": float(out.at[t, "risk"]),
                            "top_features": [{"feature": k, "shap": round(float(v), 4)} for k, v in s.items()]})
        res["shap_top_alarms"] = drivers
    else:
        H60 = h_steps[-1]
        res.update({"per_horizon": {60: {"test": compare(alarms_test, fail, H60, g, te).to_dict("index"),
                                         "val": compare(alarms_test, fail, H60, g, va).to_dict("index")}},
                    "recommended_horizon_min": 60, "recommended_by": "fixed (unsupervised risk uses a 60 min window)"})
        out["risk"] = out["unsup_risk"]
        out["level"] = out["unsup_level"]
        out["risk_kind"] = "UNSUPERVISED risk (percentile, not a probability)"

    out.to_parquet(processed(dataset) / f"risk{sfx}.parquet", index=False)
    sig.to_parquet(processed(dataset) / f"precursors{sfx}.parquet", index=False)
    hm = res["recommended_horizon_min"]
    n_scored = int(pd.DataFrame(res["per_horizon"][hm]["test"]).T["episodes"].max())
    res["test_episodes_scored"] = n_scored
    res["enough_test_episodes"] = n_scored >= 5
    res["seconds"] = round(time.time() - t0, 1)
    (artifacts(dataset) / f"prediction{sfx}.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"[{dataset}] prediction, target {target} ({label_kind} episodes: {res['episodes_per_split']}; {cal_rule}); horizon {hm} min; "
          f"test{'' if n_scored >= 5 else ' (FEWER THAN 5 EPISODES: not enough to judge)'}:")
    print(pd.DataFrame(res["per_horizon"][hm]["test"]).T.to_string())
    return res
