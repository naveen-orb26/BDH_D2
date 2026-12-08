"""Thin-split threshold calibration comparison for unlabelled datasets (Task C3).

Compares calibration modes ("val", "train", "cv_train_val") across configurable percentiles
without touching test data during threshold selection. Evaluates:
- synthetic detection rate per burst size (3x, 10x, 30x train p95) + unseen_event + volume_spike
- clean flag rate (false-alarm side on clean sampled test units)
- flagged fraction on the full held-out test tail

    python -m logpulse.eval.calibration --dataset healthapp
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from logpulse.common.config import LABELLED, SEED, artifacts, processed
from logpulse.detect import registry
from logpulse.detect.run import cv_train_val_scores, pick_threshold
from logpulse.eval.inject import N_PER_KIND, score_all


def evaluate_calibration_frames(
    units: pd.DataFrame,
    counts: pd.DataFrame,
    templates: pd.DataFrame,
    train_p95_errors: float,
    calibrations: tuple[str, ...] = ("val", "train", "cv_train_val"),
    percentiles: tuple[float, ...] = (0.99, 0.95),
    seed: int = SEED,
) -> list[dict]:
    """Side-by-side comparison of unlabelled calibration modes on in-memory frames."""
    units = units.set_index("unit_id", drop=False)
    counts = counts.loc[units.index]
    templates = templates.set_index("template_id") if "template_id" in templates.columns else templates

    tr = units["split"] == "train"
    val = units["split"] == "val"
    tv = tr | val
    te = units["split"] == "test"
    ctx = {"seed": seed, "units": units, "units_train": units[tr]}

    models = {}
    scores = pd.DataFrame(index=units.index)
    for name in registry.available(False):
        det = registry.DETECTORS[name]
        m = det.fit(counts[tr], ctx)
        if m is not None:
            models[name] = m
            scores[name] = det.score(m, counts, ctx)

    oof_cache = {
        name: cv_train_val_scores(name, counts[tv], units[tv], units, seed=seed)
        for name in models if name != "D1"
    }

    test_ids = units.index[te]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(test_ids), size=min(N_PER_KIND, len(test_ids)), replace=False))
    sample_ids = test_ids[pick]

    err_t = templates[(templates["category"] == "error") & templates.index.str.startswith("E")]
    err_tid = err_t["count"].idxmax() if len(err_t) else templates["count"].idxmax()

    rows = []
    for calib in calibrations:
        for pct in percentiles:
            thresholds = {}
            for name in models:
                s_calib = None
                if name != "D1":
                    if calib == "val":
                        s_calib = scores.loc[val, name]
                    elif calib == "train":
                        s_calib = scores.loc[tr, name]
                    elif calib == "cv_train_val":
                        s_calib = oof_cache[name]
                    else:
                        raise ValueError(f"Unknown calibration {calib!r}")
                thr, _ = pick_threshold(
                    name, scores.loc[val, name], None,
                    s_calib=s_calib, calibration=calib, percentile=pct,
                )
                thresholds[name] = {"threshold": thr}

            test_fired = score_all(models, thresholds, counts.loc[test_ids], units.loc[test_ids])
            test_flagged_fraction = round(float(test_fired.any(axis=1).mean()), 4)

            clean = score_all(models, thresholds, counts.loc[sample_ids], units.loc[sample_ids])
            clean_flag_rate = round(float(clean.any(axis=1).mean()), 4)

            burst_rates = {}
            for mult in [3, 10, 30]:
                size = int(max(20, mult * train_p95_errors))
                X, U = counts.loc[sample_ids].copy(), units.loc[sample_ids].copy()
                X[err_tid] += size
                U["n_lines"] += size
                U["n_error"] += size
                f = score_all(models, thresholds, X, U)
                burst_rates[f"{mult}x_p95 ({size} lines)"] = round(float(f.any(axis=1).mean()), 4)

            # Volume x5
            Xv, Uv = counts.loc[sample_ids].copy() * 5, units.loc[sample_ids].copy()
            Uv["n_lines"] *= 5
            Uv["n_error"] *= 5
            vol_rate = round(float(score_all(models, thresholds, Xv, Uv).any(axis=1).mean()), 4)

            rows.append({
                "calibration": calib,
                "percentile": pct,
                "thresholds": {k: round(v["threshold"], 4) for k, v in thresholds.items()},
                "clean_flag_rate": clean_flag_rate,
                "test_flagged_fraction": test_flagged_fraction,
                "volume_x5_rate": vol_rate,
                "error_burst_by_size": burst_rates,
            })
    return rows


def compare_calibrations(
    dataset: str,
    calibrations: tuple[str, ...] = ("val", "train", "cv_train_val"),
    percentiles: tuple[float, ...] = (0.99, 0.95),
) -> dict:
    """Run C3 calibration comparison on a processed unlabelled dataset (or skip cleanly if absent)."""
    if dataset in LABELLED:
        return {"dataset": dataset, "skipped": True, "reason": "labelled dataset thresholds stay on val best-F1"}
    out_dir, art_dir = processed(dataset), artifacts(dataset)
    if not (out_dir / "units.parquet").exists():
        return {"dataset": dataset, "skipped": True, "reason": "TBD (data not available)"}

    units = pd.read_parquet(out_dir / "units.parquet")
    counts = pd.read_parquet(out_dir / "counts.parquet").set_index("unit_id")
    templates = pd.read_parquet(out_dir / "templates.parquet")
    chunk = json.loads((art_dir / "chunking.json").read_text())
    rows = evaluate_calibration_frames(
        units, counts, templates, chunk["baseline"]["n_error"]["p95"],
        calibrations=calibrations, percentiles=percentiles,
    )
    return {
        "dataset": dataset,
        "val_units": int((units["split"] == "val").sum()),
        "train_units": int((units["split"] == "train").sum()),
        "test_units": int((units["split"] == "test").sum()),
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="healthapp")
    a = p.parse_args()
    print(json.dumps(compare_calibrations(a.dataset), indent=2))
