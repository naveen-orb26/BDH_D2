"""SYNTHETIC anomaly injection into test units (count-table level), for datasets without labels.

Three kinds, each injected into the same N random test units (seed 42), then scored with the FROZEN detectors
and thresholds:
- error_burst:   add max(20, 3 x train p95 of errors) lines of the most common error event type
                 (also reported at 10x and 30x: detection depends on burst size)
- unseen_event:  add 5 lines of a brand-new event type (only D1 can see a new column: says so in the output)
- volume_spike:  multiply every count in the unit by 5
Results are always labelled SYNTHETIC: they show the detectors react, not real-world accuracy.
"""
import json
import pickle

import numpy as np
import pandas as pd

from logpulse.common.config import SEED, artifacts, processed
from logpulse.detect import registry

N_PER_KIND = 50


def score_all(models, thresholds, X: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    ctx = {"units": units, "seed": SEED}
    fired = {}
    for name, m in models.items():
        s = registry.DETECTORS[name].score(m, X, ctx)
        fired[name] = (s >= thresholds[name]["threshold"]).to_numpy()
    return pd.DataFrame(fired, index=X.index)


def run_injection(dataset: str) -> dict:
    out, art = processed(dataset), artifacts(dataset)
    units = pd.read_parquet(out / "units.parquet").set_index("unit_id", drop=False)
    counts = pd.read_parquet(out / "counts.parquet").set_index("unit_id").loc[units.index]
    templates = pd.read_parquet(out / "templates.parquet").set_index("template_id")
    with open(art / "models.pkl", "rb") as f:
        models = pickle.load(f)
    thresholds = json.loads((art / "thresholds.json").read_text())
    chunk = json.loads((art / "chunking.json").read_text())

    test_ids = units.index[units["split"] == "test"]
    if "label" in units and units["label"].notna().any():          # inject only into normal units when labels exist
        test_ids = units.index[(units["split"] == "test") & (units["label"].fillna(0) == 0)]
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(test_ids), size=min(N_PER_KIND, len(test_ids)), replace=False))
    ids = test_ids[pick]

    err_t = templates[(templates["category"] == "error") & templates.index.str.startswith("E")]
    err_tid = err_t["count"].idxmax() if len(err_t) else templates["count"].idxmax()
    burst = int(max(20, 3 * chunk["baseline"]["n_error"]["p95"]))

    clean = score_all(models, thresholds, counts.loc[ids], units.loc[ids])
    res = {"mode": "SYNTHETIC injected anomalies (not real labels)", "per_kind_n": len(ids),
           "error_template": err_tid, "error_burst_lines": burst,
           "clean_flag_rate": round(float(clean.any(axis=1).mean()), 4), "detection_rate": {}, "per_detector": {}}
    for kind in ["error_burst", "unseen_event", "volume_spike"]:
        X, U = counts.loc[ids].copy(), units.loc[ids].copy()
        if kind == "error_burst":
            X[err_tid] += burst
            U["n_lines"] += burst
            U["n_error"] += burst
        elif kind == "unseen_event":
            X["N_INJECTED"] = 5
            U["n_lines"] += 5
            U["n_new_templates"] += 1
        else:
            X *= 5
            U["n_lines"] *= 5
            U["n_error"] *= 5
        f = score_all(models, thresholds, X, U)
        unsup = [c for c in f.columns if c != "SUP"]
        res["detection_rate"][kind] = {"vote_any_unsupervised": round(float(f[unsup].any(axis=1).mean()), 4),
                                       "vote_2plus_unsupervised": round(float((f[unsup].sum(axis=1) >= 2).mean()), 4)}
        res["per_detector"][kind] = {d: round(float(f[d].mean()), 4) for d in f.columns}
    # how detection depends on burst size (error burst at 3x, 10x, 30x the train p95 of errors per unit)
    res["error_burst_by_size"] = {}
    for mult in [3, 10, 30]:
        size = int(max(20, mult * chunk["baseline"]["n_error"]["p95"]))
        X, U = counts.loc[ids].copy(), units.loc[ids].copy()
        X[err_tid] += size
        U["n_lines"] += size
        U["n_error"] += size
        f = score_all(models, thresholds, X, U)
        res["error_burst_by_size"][f"{mult}x_p95 ({size} lines)"] = round(float(f[[c for c in f.columns if c != "SUP"]]
                                                                         .any(axis=1).mean()), 4)
    res["note"] = ("unseen_event adds a column the count models never saw, so only D1 can catch it by design; "
                   "injection is done on the count table, not on raw lines")
    return res
