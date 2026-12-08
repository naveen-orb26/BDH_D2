"""Drift diagnostic & periodic Drain3 re-learning experiment (Task C2).

1. Drift diagnostic:
   - New-event-type rate over time (share of lines matching post-freeze N* templates).
   - Train-vs-test event-type distribution distance (JSD base-2, L1/TVD, Cosine).
   - Saves artifacts/<dataset>/drift_timeline.parquet + artifacts/<dataset>/drift_summary.json.
2. Periodic Drain3 re-learning experiment (behind config.DRAIN_PERIODIC_RELEARN, default OFF):
   - Simulates re-learning Drain3 every `relearn_every_units` on the most recent `lookback_units`
     of masked log messages, comparing novel-template rate vs frozen train-only Drain3.
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

import numpy as np
import pandas as pd
from drain3 import TemplateMiner

from logpulse.common.config import DRAIN_PERIODIC_RELEARN, artifacts, processed
from logpulse.ingest.parser import drain_config


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence in [0, 1] (log base 2)."""
    p_s = p.astype(float)
    q_s = q.astype(float)
    if p_s.sum() <= 0 or q_s.sum() <= 0:
        return 0.0
    p_n = p_s / p_s.sum()
    q_n = q_s / q_s.sum()
    m = 0.5 * (p_n + q_n)

    def _kl(a, b):
        mask = a > eps
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))

    return round(float(np.clip(0.5 * _kl(p_n, m) + 0.5 * _kl(q_n, m), 0.0, 1.0)), 6)


def distribution_distances(train_counts: np.ndarray, test_counts: np.ndarray) -> dict:
    """Return JSD (base 2), Total Variation Distance (0.5 * L1), and Cosine distance."""
    if train_counts.sum() <= 0 or test_counts.sum() <= 0:
        return {"jsd_base2": 0.0, "tvd": 0.0, "cosine_distance": 0.0}
    p = train_counts.astype(float) / train_counts.sum()
    q = test_counts.astype(float) / test_counts.sum()
    tvd = float(0.5 * np.abs(p - q).sum())
    denom = float(np.linalg.norm(p) * np.linalg.norm(q))
    cos_dist = float(1.0 - np.dot(p, q) / denom) if denom > 0 else 0.0
    return {
        "jsd_base2": js_divergence(p, q),
        "tvd": round(tvd, 6),
        "cosine_distance": round(max(0.0, cos_dist), 6),
    }


def compute_drift(dataset: str, save: bool = True) -> dict:
    """Compute per-unit drift timeline and train-vs-test distance for a processed dataset."""
    out_dir = processed(dataset)
    art_dir = artifacts(dataset)
    u_path = out_dir / "units.parquet"
    c_path = out_dir / "counts.parquet"
    if not u_path.exists() or not c_path.exists():
        return {"dataset": dataset, "skipped": True, "reason": "TBD (data not available)"}

    units = pd.read_parquet(u_path).sort_values(["start", "unit_id"]).set_index("unit_id", drop=False)
    counts = pd.read_parquet(c_path).set_index("unit_id").loc[units.index]

    n_cols = [c for c in counts.columns if c.startswith("N")]
    new_lines = counts[n_cols].sum(axis=1) if n_cols else pd.Series(0, index=units.index)
    new_line_rate = (new_lines / units["n_lines"].clip(lower=1)).astype(float)

    tr_mask = units["split"] == "train"
    va_mask = units["split"] == "val"
    te_mask = units["split"] == "test"

    train_vec = counts[tr_mask].sum(axis=0).to_numpy(dtype=float)
    val_vec = counts[va_mask].sum(axis=0).to_numpy(dtype=float)
    test_vec = counts[te_mask].sum(axis=0).to_numpy(dtype=float)

    unit_jsd = [js_divergence(train_vec, row.to_numpy(dtype=float)) for _, row in counts.iterrows()]

    timeline = pd.DataFrame(
        {
            "unit_id": units["unit_id"].values,
            "start": units["start"].values,
            "split": units["split"].values,
            "n_lines": units["n_lines"].values,
            "n_new_templates": units["n_new_templates"].values,
            "n_new_lines": new_lines.values,
            "new_event_line_rate": np.round(new_line_rate.values, 6),
            "jsd_vs_train": unit_jsd,
        }
    )

    tr_vs_te = distribution_distances(train_vec, test_vec)
    tr_vs_va = distribution_distances(train_vec, val_vec)
    summary = {
        "dataset": dataset,
        "n_units": int(len(units)),
        "n_templates": int(counts.shape[1]),
        "n_new_templates_total": int(len(n_cols)),
        "train_vs_val_distance": tr_vs_va,
        "train_vs_test_distance": tr_vs_te,
        "new_event_line_rate_by_split": {
            sp: round(float(new_lines[units["split"] == sp].sum() / max(units.loc[units["split"] == sp, "n_lines"].sum(), 1)), 6)
            for sp in ["train", "val", "test"]
        },
        "units_with_new_events_share": {
            sp: round(float((new_lines[units["split"] == sp] > 0).mean()), 6)
            for sp in ["train", "val", "test"]
        },
    }

    if save:
        art_dir.mkdir(parents=True, exist_ok=True)
        timeline.to_parquet(art_dir / "drift_timeline.parquet", index=False)
        (art_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def simulate_periodic_relearn(
    messages_by_unit: Sequence[Sequence[str]],
    train_units: int,
    drain_params: dict | None = None,
    enabled: bool = DRAIN_PERIODIC_RELEARN,
    relearn_every_units: int = 10,
    lookback_units: int = 20,
) -> dict:
    """Experiment (default OFF): compare frozen train-only Drain3 vs periodic re-learning on recent units.

    When `enabled=False`, matches production `parser.py` behavior (frozen tree after `train_units`).
    When `enabled=True`, re-trains the Drain3 miner every `relearn_every_units` on the most recent
    `lookback_units` of masked messages.
    """
    params = drain_params or {"sim_th": 0.5, "depth": 4}
    cfg = drain_config(params)

    def _fit_miner(unit_slices: Sequence[Sequence[str]]) -> TemplateMiner:
        m = TemplateMiner(persistence_handler=None, config=cfg)
        for msgs in unit_slices:
            for msg in msgs:
                m.add_log_message(msg)
        return m

    miner = _fit_miner(messages_by_unit[:train_units])
    total_post = matched_post = novel_post = relearns = 0
    per_unit_novel_rate = []

    for i in range(train_units, len(messages_by_unit)):
        if enabled and (i - train_units) > 0 and (i - train_units) % relearn_every_units == 0:
            start = max(0, i - lookback_units)
            miner = _fit_miner(messages_by_unit[start:i])
            relearns += 1

        u_tot = u_nov = 0
        for msg in messages_by_unit[i]:
            tokens = miner.drain.get_content_as_tokens(msg)
            c = miner.drain.tree_search(miner.drain.root_node, tokens, miner.drain.sim_th, True)
            u_tot += 1
            if c is None:
                u_nov += 1
            else:
                matched_post += 1
        total_post += u_tot
        novel_post += u_nov
        per_unit_novel_rate.append(round(u_nov / max(u_tot, 1), 6))

    return {
        "enabled": bool(enabled),
        "relearns": int(relearns),
        "post_train_messages": int(total_post),
        "matched_messages": int(matched_post),
        "novel_messages": int(novel_post),
        "novel_rate": round(novel_post / max(total_post, 1), 6),
        "per_unit_novel_rate": per_unit_novel_rate,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all")
    a = p.parse_args()
    from logpulse.common.config import DATASETS
    for ds in DATASETS if a.dataset == "all" else [a.dataset]:
        res = compute_drift(ds)
        print(json.dumps(res, indent=2))
