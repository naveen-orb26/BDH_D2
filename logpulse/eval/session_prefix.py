"""EXPERIMENTAL (Task C4): HDFS session-prefix anomaly scoring prototype.

Scores each session (block) from only its first k events (k in {3, 5, 10}) using the existing
supervised (SUP) or count-based (D2, D5) detector, and measures how many events / seconds
before session end the first correct flag arrives. Real HDFS results: TBD (data not available).
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

import numpy as np
import pandas as pd

from logpulse.common.config import SEED, processed
from logpulse.detect import registry
from logpulse.detect.run import pick_threshold
from logpulse.eval.evaluator import metrics


def prefix_counts_matrix(
    events: pd.DataFrame,
    session_ids: Sequence[str],
    all_templates: Sequence[str],
    k: int,
) -> pd.DataFrame:
    """Build count matrix over the first `k` chronological events per session."""
    sub = events[events["session_id"].isin(session_ids)].sort_values(["session_id", "ts", "line_no"])
    first_k = sub.groupby("session_id", sort=False).head(k)
    piv = first_k.pivot_table(index="session_id", columns="template_id", values="line_no", aggfunc="count", fill_value=0)
    return piv.reindex(index=session_ids, columns=all_templates, fill_value=0).astype(float)


def evaluate_session_prefix_frames(
    events: pd.DataFrame,
    units: pd.DataFrame,
    detector_name: str = "SUP",
    k_values: Sequence[int] = (3, 5, 10),
    seed: int = SEED,
) -> dict:
    """Experimental: fit on full train sessions, pick val threshold, score test sessions at first-k prefixes."""
    units = units.set_index("unit_id", drop=False)
    all_tpls = sorted(events["template_id"].unique())
    full_counts = prefix_counts_matrix(events, units.index.tolist(), all_tpls, k=int(events.groupby("session_id").size().max()))

    tr = units["split"] == "train"
    va = units["split"] == "val"
    te = units["split"] == "test"

    det = registry.DETECTORS[detector_name]
    ctx = {"seed": seed, "units": units, "units_train": units[tr]}
    model = det.fit(full_counts[tr], ctx)
    if model is None:
        raise ValueError(f"{detector_name} could not fit (single class in train)")

    s_val = det.score(model, full_counts[va], ctx)
    thr, _ = pick_threshold(detector_name, s_val, units.loc[va, "label"].astype(int))

    test_ids = units.index[te].tolist()
    y_test = units.loc[te, "label"].astype(int).to_numpy()
    te_events = events[events["session_id"].isin(test_ids)].sort_values(["session_id", "ts", "line_no"])
    sess_meta = te_events.groupby("session_id").agg(n_events=("line_no", "size"), end_ts=("ts", "max"))

    by_k = {}
    first_correct_k: dict[str, int] = {}
    events_lead: list[int] = []
    seconds_lead: list[float] = []

    for k in sorted(k_values):
        Xk = prefix_counts_matrix(te_events, test_ids, all_tpls, k=k)
        sk = det.score(model, Xk, ctx).to_numpy(dtype=float)
        pk = (sk >= thr).astype(int)
        by_k[str(k)] = {"threshold": round(float(thr), 4), **metrics(y_test, pk, sk, test_days=1.0)}
        for uid, yt, pt in zip(test_ids, y_test, pk):
            if yt == 1 and pt == 1 and uid not in first_correct_k:
                first_correct_k[uid] = k
                grp = te_events[te_events["session_id"] == uid]
                idx_k = min(k, len(grp)) - 1
                ts_k = grp.iloc[idx_k]["ts"]
                n_tot = int(sess_meta.at[uid, "n_events"])
                end_ts = sess_meta.at[uid, "end_ts"]
                events_lead.append(max(0, n_tot - min(k, n_tot)))
                seconds_lead.append(max(0.0, float((end_ts - ts_k).total_seconds())))

    pos_total = int(y_test.sum())
    return {
        "experimental": True,
        "detector": detector_name,
        "k_values": list(sorted(k_values)),
        "by_k": by_k,
        "true_positive_sessions_caught_early": len(first_correct_k),
        "test_anomalous_sessions": pos_total,
        "median_events_before_end": float(np.median(events_lead)) if events_lead else None,
        "median_seconds_before_end": round(float(np.median(seconds_lead)), 2) if seconds_lead else None,
    }


def evaluate_hdfs_prefix(dataset: str = "hdfs") -> dict:
    """Run C4 experimental prototype on HDFS if processed data exists, else skip cleanly."""
    ev_p = processed(dataset) / "events.parquet"
    u_p = processed(dataset) / "units.parquet"
    if not ev_p.exists() or not u_p.exists():
        msg = f"[{dataset}] TBD (data not available): missing {ev_p}"
        print(msg)
        return {"dataset": dataset, "experimental": True, "skipped": True, "reason": "TBD (data not available)"}
    events = pd.read_parquet(ev_p)
    units = pd.read_parquet(u_p)
    return {"dataset": dataset, "skipped": False, **evaluate_session_prefix_frames(events, units)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="hdfs")
    a = p.parse_args()
    print(json.dumps(evaluate_hdfs_prefix(a.dataset), indent=2))
