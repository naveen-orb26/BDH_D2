"""Walk-forward evaluation generator and BGL drift experiment (reusable by Milestone 3 detect/predict.py).

    python -m logpulse.eval.walkforward --dataset bgl
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from logpulse.common.config import LABELLED, SEED, processed
from logpulse.detect import registry
from logpulse.detect.run import pick_threshold
from logpulse.eval.evaluator import metrics


@dataclass(frozen=True)
class WalkForwardSlice:
    fold: int
    train_slice: slice
    val_slice: slice
    test_slice: slice


def iter_walkforward_slices(
    n_units: int,
    lookback_units: int,
    val_units: int,
    test_units: int,
    step_units: int | None = None,
    first_test_idx: int | None = None,
) -> Iterator[WalkForwardSlice]:
    """Yield chronological WalkForwardSlice(fold, train_slice, val_slice, test_slice).

    Each fold trains on the most recent `lookback_units` before `val`, selects thresholds on `val_units`,
    and evaluates on `test_units`, advancing by `step_units` (defaults to `test_units`).
    """
    if lookback_units <= 0 or val_units <= 0 or test_units <= 0:
        raise ValueError("lookback_units, val_units, and test_units must be positive")
    step = step_units or test_units
    if step <= 0:
        raise ValueError("step_units must be positive")

    start_test = first_test_idx if first_test_idx is not None else (lookback_units + val_units)
    if start_test < val_units + 1:
        raise ValueError(f"first_test_idx={start_test} too small for val_units={val_units}")

    fold = 0
    pos = start_test
    while pos < n_units:
        t_end = min(pos + test_units, n_units)
        v_end = pos
        v_start = v_end - val_units
        tr_end = v_start
        tr_start = max(0, tr_end - lookback_units)
        if tr_end <= tr_start or v_end <= v_start or t_end <= pos:
            break
        yield WalkForwardSlice(
            fold=fold,
            train_slice=slice(tr_start, tr_end),
            val_slice=slice(v_start, v_end),
            test_slice=slice(pos, t_end),
        )
        fold += 1
        pos += step


def _score_and_eval_slice(
    det_name: str,
    X_train: pd.DataFrame,
    u_train: pd.DataFrame,
    X_val: pd.DataFrame,
    u_val: pd.DataFrame,
    X_test: pd.DataFrame,
    u_test: pd.DataFrame,
    units_all: pd.DataFrame,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    det = registry.DETECTORS[det_name]
    ctx_tr = {"seed": seed, "units": units_all, "units_train": u_train}
    model = det.fit(X_train, ctx_tr)
    if model is None:
        return None
    s_val = det.score(model, X_val, {"seed": seed, "units": units_all})
    y_val = u_val["label"].astype(int)
    thr, _ = pick_threshold(det_name, s_val, y_val)
    s_test = det.score(model, X_test, {"seed": seed, "units": units_all})
    y_test = u_test["label"].astype(int).to_numpy()
    pred_test = (s_test >= thr).to_numpy(dtype=int)
    return y_test, pred_test, s_test.to_numpy(dtype=float), float(thr)


def evaluate_walkforward_frames(
    units: pd.DataFrame,
    counts: pd.DataFrame,
    detectors: tuple[str, ...] = ("D5", "SUP"),
    lookback_units: int = 2000,
    val_units: int = 500,
    step_units: int = 500,
    test_units: int | None = None,
    seed: int = SEED,
) -> dict:
    """Compare rolling walk-forward refitting against single 60/20/20 split on the same test region."""
    units = units.sort_values(["start", "unit_id"]).set_index("unit_id", drop=False)
    counts = counts.loc[units.index]
    n = len(units)
    t_step = test_units or step_units

    if "split" in units.columns and (units["split"] == "test").any():
        first_test_idx = int(np.flatnonzero(units["split"] == "test")[0])
        tr_mask = units["split"] == "train"
        va_mask = units["split"] == "val"
    else:
        c60 = int(round(0.6 * n))
        c80 = int(round(0.8 * n))
        first_test_idx = c80
        tr_mask = pd.Series([i < c60 for i in range(n)], index=units.index)
        va_mask = pd.Series([(c60 <= i < c80) for i in range(n)], index=units.index)

    slices = list(
        iter_walkforward_slices(
            n_units=n,
            lookback_units=lookback_units,
            val_units=val_units,
            test_units=t_step,
            step_units=step_units,
            first_test_idx=first_test_idx,
        )
    )
    if not slices:
        raise ValueError("No walk-forward folds generated for the given dataset length and slice sizes")

    pooled_start = slices[0].test_slice.start
    pooled_end = slices[-1].test_slice.stop
    u_pooled = units.iloc[pooled_start:pooled_end]
    X_pooled = counts.iloc[pooled_start:pooled_end]
    pooled_days = max((u_pooled["end"].max() - u_pooled["start"].min()).total_seconds() / 86400.0, 1e-6)

    out = {
        "n_units": int(n),
        "n_folds": len(slices),
        "lookback_units": int(lookback_units),
        "val_units": int(val_units),
        "step_units": int(step_units),
        "test_region": [int(pooled_start), int(pooled_end)],
        "detectors": {},
    }

    for d in detectors:
        per_fold = []
        wf_y, wf_pred, wf_score = [], [], []
        for s in slices:
            u_tr, X_tr = units.iloc[s.train_slice], counts.iloc[s.train_slice]
            u_va, X_va = units.iloc[s.val_slice], counts.iloc[s.val_slice]
            u_te, X_te = units.iloc[s.test_slice], counts.iloc[s.test_slice]
            res = _score_and_eval_slice(d, X_tr, u_tr, X_va, u_va, X_te, u_te, units, seed)
            if res is None:
                per_fold.append({"fold": s.fold, "skipped": "single class in train slice"})
                continue
            y_t, p_t, sc_t, thr = res
            days_f = max((u_te["end"].max() - u_te["start"].min()).total_seconds() / 86400.0, 1e-6)
            fm = metrics(y_t, p_t, sc_t, days_f)
            per_fold.append({
                "fold": s.fold,
                "test_units": int(len(u_te)),
                "test_anomalous": int(y_t.sum()),
                "threshold": round(thr, 4),
                **fm,
            })
            wf_y.append(y_t)
            wf_pred.append(p_t)
            wf_score.append(sc_t)

        pooled_wf = (
            metrics(np.concatenate(wf_y), np.concatenate(wf_pred), np.concatenate(wf_score), pooled_days)
            if wf_y else None
        )

        single_res = _score_and_eval_slice(
            d,
            counts[tr_mask], units[tr_mask],
            counts[va_mask], units[va_mask],
            X_pooled, u_pooled,
            units, seed,
        )
        single_metrics = None
        if single_res is not None:
            y_s, p_s, sc_s, thr_s = single_res
            single_metrics = {"threshold": round(thr_s, 4), **metrics(y_s, p_s, sc_s, pooled_days)}

        out["detectors"][d] = {
            "per_fold": per_fold,
            "pooled_walkforward": pooled_wf,
            "single_split_same_region": single_metrics,
        }
    return out


def evaluate_walkforward(
    dataset: str = "bgl",
    lookback_units: int = 2000,
    val_units: int = 500,
    step_units: int = 500,
) -> dict:
    """Run walk-forward evaluation on a processed labelled dataset, or skip cleanly if absent."""
    if dataset not in LABELLED:
        return {"dataset": dataset, "skipped": True, "reason": "walk-forward labelled eval applies to labelled sets"}
    u_path = processed(dataset) / "units.parquet"
    c_path = processed(dataset) / "counts.parquet"
    if not u_path.exists() or not c_path.exists():
        msg = f"[{dataset}] TBD (data not available): missing {u_path}"
        print(msg)
        return {"dataset": dataset, "skipped": True, "reason": "TBD (data not available)"}

    units = pd.read_parquet(u_path)
    counts = pd.read_parquet(c_path).set_index("unit_id")
    return {"dataset": dataset, "skipped": False, **evaluate_walkforward_frames(
        units, counts, lookback_units=lookback_units, val_units=val_units, step_units=step_units
    )}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="bgl")
    p.add_argument("--lookback", type=int, default=2000)
    p.add_argument("--val-units", type=int, default=500)
    p.add_argument("--step", type=int, default=500)
    a = p.parse_args()
    import json
    print(json.dumps(evaluate_walkforward(a.dataset, a.lookback, a.val_units, a.step), indent=2))
