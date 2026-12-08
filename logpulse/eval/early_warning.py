"""Stricter burst-onset early-warning evaluation (reusable by Milestone 3 detect/predict.py).

Key rules:
- Burst-onset evaluation: only the FIRST window of each burst counts as a target onset;
  windows already inside any burst are excluded from both prior warnings and the chance denominator.
- Flag sources evaluated separately: D5, vote_2plus, vote_any.
- Horizons are defined in WINDOWS (`horizon_windows`); helper converts minutes -> windows with warning
  when non-integer.
- Persistence baseline: "the previous window was flagged" (lag-1 non-burst window).
- Bootstrap 95% CI (fixed seed) for (early_flag_rate - chance_rate).
- Loud failure if feature timestamps leak past prediction window end.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from logpulse.common.config import LABELLED, SEED, artifacts, processed

DEFAULT_HORIZON_WINDOWS = 6
LOW_CONFIDENCE_MIN_BURSTS = 15
FLAG_SOURCES = ("D5", "vote_2plus", "vote_any")


@dataclass(frozen=True)
class EarlyWarningConfig:
    horizon_windows: int = DEFAULT_HORIZON_WINDOWS
    bootstrap_iters: int = 1000
    seed: int = SEED
    low_confidence_min_bursts: int = LOW_CONFIDENCE_MIN_BURSTS


def minutes_to_windows(minutes: float, window_s: int) -> int:
    """Convert a horizon in minutes to whole windows, warning if not an exact integer."""
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    if minutes <= 0:
        raise ValueError(f"minutes must be positive, got {minutes}")
    exact = (minutes * 60.0) / float(window_s)
    rounded = max(1, int(round(exact)))
    if abs(exact - round(exact)) > 1e-9:
        warnings.warn(
            f"{minutes} min on {window_s} s windows is {exact:.2f} windows (not a whole number); "
            f"using {rounded} window(s).",
            UserWarning,
            stacklevel=2,
        )
    return rounded


def validate_causal_alignment(
    units: pd.DataFrame,
    feature_max_ts: pd.Series | None = None,
) -> None:
    """Fail loudly if unit intervals are invalid or features use timestamps after window end."""
    if units.empty:
        raise ValueError("units DataFrame is empty")
    starts = pd.to_datetime(units["start"])
    ends = pd.to_datetime(units["end"])
    if (ends < starts).any():
        raise ValueError("Invalid unit interval: end < start")
    if not starts.is_monotonic_increasing:
        raise ValueError("Units must be ordered chronologically by start timestamp")
    if feature_max_ts is not None:
        fmax = pd.to_datetime(feature_max_ts)
        if len(fmax) != len(units):
            raise ValueError("feature_max_ts length does not match units")
        if (fmax.to_numpy() > ends.to_numpy()).any():
            raise ValueError("Future leakage detected: feature timestamp exceeds prediction window end")


def extract_flag_sources(scores: pd.DataFrame) -> pd.DataFrame:
    """Build boolean flag columns D5, vote_2plus, vote_any from scores.parquet (unsupervised)."""
    unsup_cols = [c for c in scores.columns if c.startswith("fired_") and c != "fired_SUP"]
    if not unsup_cols:
        raise ValueError("No unsupervised fired_* columns found in scores")
    unsup_sum = scores[unsup_cols].astype(int).sum(axis=1)
    d5 = scores["fired_D5"].astype(bool) if "fired_D5" in scores.columns else pd.Series(False, index=scores.index)
    return pd.DataFrame(
        {
            "D5": d5.to_numpy(dtype=bool),
            "vote_2plus": (unsup_sum >= 2).to_numpy(dtype=bool),
            "vote_any": (unsup_sum >= 1).to_numpy(dtype=bool),
        },
        index=scores.index,
    )


def burst_onsets(target: pd.Series, starts: pd.Series, window_s: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (in_burst, is_onset) aligned to chronologically sorted windows."""
    t = target.to_numpy(dtype=bool)
    s = pd.to_datetime(starts)
    width = pd.Timedelta(seconds=int(window_s))
    is_onset = np.zeros(len(t), dtype=bool)
    prev_target_ts = None
    for i, is_t in enumerate(t):
        if is_t:
            cur_ts = s.iloc[i]
            if prev_target_ts is None or (cur_ts - prev_target_ts) > width:
                is_onset[i] = True
            prev_target_ts = cur_ts
        else:
            prev_target_ts = None
    return t, is_onset


def _bootstrap_diff_ci(
    onset_hits: np.ndarray,
    nonburst_hits: np.ndarray,
    iters: int,
    seed: int,
) -> list[float] | None:
    if len(onset_hits) == 0 or len(nonburst_hits) == 0:
        return None
    rng = np.random.default_rng(seed)
    o_n, c_n = len(onset_hits), len(nonburst_hits)
    diffs = np.empty(iters, dtype=float)
    for b in range(iters):
        o_idx = rng.integers(0, o_n, size=o_n)
        c_idx = rng.integers(0, c_n, size=c_n)
        diffs[b] = onset_hits[o_idx].mean() - nonburst_hits[c_idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_flag_source(
    starts: pd.Series,
    in_burst: np.ndarray,
    is_onset: np.ndarray,
    flag: np.ndarray,
    horizon_windows: int,
    bootstrap_iters: int = 1000,
    seed: int = SEED,
) -> dict:
    """Evaluate one boolean flag series against burst onsets and non-burst chance/persistence baselines."""
    if horizon_windows < 1:
        raise ValueError(f"horizon_windows must be >= 1, got {horizon_windows}")
    eligible = flag & (~in_burst)
    ts_arr = pd.to_datetime(starts).to_numpy()
    onset_indices = np.flatnonzero(is_onset)
    nonburst_indices = np.flatnonzero(~in_burst)

    onset_hits = []
    lead_minutes = []
    lead_windows = []
    persistence_hits = []

    for idx in onset_indices:
        lo = max(0, idx - horizon_windows)
        prior = [j for j in range(lo, idx) if eligible[j]]
        hit = len(prior) > 0
        onset_hits.append(hit)
        if hit:
            earliest = prior[0]
            lead_min = float((ts_arr[idx] - ts_arr[earliest]) / np.timedelta64(1, "m"))
            lead_minutes.append(round(lead_min, 2))
            lead_windows.append(int(idx - earliest))
        persistence_hits.append(bool(idx > 0 and eligible[idx - 1]))

    nonburst_hits = [
        any(eligible[j] for j in range(max(0, idx - horizon_windows), idx))
        for idx in nonburst_indices
    ]
    nonburst_pers_hits = [
        bool(idx > 0 and eligible[idx - 1])
        for idx in nonburst_indices
    ]

    onset_arr = np.asarray(onset_hits, dtype=float)
    nonburst_arr = np.asarray(nonburst_hits, dtype=float)
    pers_arr = np.asarray(persistence_hits, dtype=float)
    pers_chance_arr = np.asarray(nonburst_pers_hits, dtype=float)

    n_bursts = int(len(onset_indices))
    early_rate = round(float(onset_arr.mean()), 4) if n_bursts else None
    chance_rate = round(float(nonburst_arr.mean()), 4) if len(nonburst_arr) else None
    pers_rate = round(float(pers_arr.mean()), 4) if n_bursts else None
    pers_chance = round(float(pers_chance_arr.mean()), 4) if len(pers_chance_arr) else None

    lift = round(early_rate - chance_rate, 4) if (early_rate is not None and chance_rate is not None) else None
    pers_lift = round(pers_rate - pers_chance, 4) if (pers_rate is not None and pers_chance is not None) else None
    ci = _bootstrap_diff_ci(onset_arr, nonburst_arr, bootstrap_iters, seed)

    beats_chance = bool(lift is not None and lift > 0 and ci is not None and ci[0] > 0)
    beats_persistence = bool(
        early_rate is not None
        and pers_rate is not None
        and lift is not None
        and pers_lift is not None
        and early_rate > pers_rate
        and lift > pers_lift
    )

    return {
        "n_bursts": n_bursts,
        "bursts_flagged": int(onset_arr.sum()) if n_bursts else 0,
        "early_flag_rate": early_rate,
        "chance_rate": chance_rate,
        "rate_minus_chance": lift,
        "diff_ci_95": ci,
        "median_lead_minutes": round(float(np.median(lead_minutes)), 2) if lead_minutes else None,
        "median_lead_windows": round(float(np.median(lead_windows)), 2) if lead_windows else None,
        "persistence_rate": pers_rate,
        "persistence_chance_rate": pers_chance,
        "persistence_rate_minus_chance": pers_lift,
        "beats_chance": beats_chance,
        "beats_persistence": beats_persistence,
    }


def evaluate_early_warning_frames(
    units: pd.DataFrame,
    flags: pd.DataFrame,
    target: pd.Series,
    window_s: int,
    target_label: str,
    config: EarlyWarningConfig | None = None,
    feature_max_ts: pd.Series | None = None,
    note: str | None = None,
) -> dict:
    """Evaluate early-warning quality on already-sliced chronological window units."""
    cfg = config or EarlyWarningConfig()
    validate_causal_alignment(units, feature_max_ts=feature_max_ts)
    in_burst, is_onset = burst_onsets(target.reindex(units.index).fillna(False), units["start"], window_s)
    n_bursts = int(is_onset.sum())

    sources_out = {}
    for src in FLAG_SOURCES:
        if src not in flags.columns:
            continue
        flag_arr = flags.reindex(units.index)[src].fillna(False).to_numpy(dtype=bool)
        sources_out[src] = evaluate_flag_source(
            starts=units["start"],
            in_burst=in_burst,
            is_onset=is_onset,
            flag=flag_arr,
            horizon_windows=cfg.horizon_windows,
            bootstrap_iters=cfg.bootstrap_iters,
            seed=cfg.seed,
        )

    any_beats_both = any(m["beats_chance"] and m["beats_persistence"] for m in sources_out.values())
    any_beats_pers = any(m["beats_persistence"] for m in sources_out.values())
    if n_bursts == 0:
        verdict = "no bursts in test split; no early-warning value demonstrated"
    elif not any_beats_both:
        verdict = "no early-warning value demonstrated"
    else:
        verdict = "positive lift over chance and persistence (check burst count and target caveat)"

    low_conf = n_bursts < cfg.low_confidence_min_bursts
    out = {
        "applicable": True,
        "target_label": target_label,
        "window_s": int(window_s),
        "horizon_windows": int(cfg.horizon_windows),
        "horizon_nominal_minutes": round(cfg.horizon_windows * window_s / 60.0, 2),
        "n_windows": int(len(units)),
        "n_burst_windows": int(in_burst.sum()),
        "n_bursts": n_bursts,
        "low_confidence": low_conf,
        "confidence_note": (
            f"low-confidence: only {n_bursts} burst(s) in test split (< {cfg.low_confidence_min_bursts})"
            if low_conf else "ok"
        ),
        "sources": sources_out,
        "any_beats_persistence": any_beats_pers,
        "verdict": verdict,
    }
    if note:
        out["note"] = note
    return out


def evaluate_early_warning(dataset: str, horizon_windows: int = DEFAULT_HORIZON_WINDOWS) -> dict:
    """Run strict burst-onset early-warning evaluation on the test split of a processed dataset."""
    out_dir, art_dir = processed(dataset), artifacts(dataset)
    chunk = json.loads((art_dir / "chunking.json").read_text())
    if chunk["unit_type"] == "session":
        return {"applicable": False, "mode": "not applicable to session units (HDFS sessions are not time windows)"}

    window_s = int(chunk["window_s"])
    units = pd.read_parquet(out_dir / "units.parquet").sort_values(["start", "unit_id"]).set_index("unit_id", drop=False)
    scores = pd.read_parquet(out_dir / "scores.parquet").set_index("unit_id").loc[units.index]

    test_mask = units["split"] == "test"
    u_test = units[test_mask]
    s_test = scores[test_mask]
    flags = extract_flag_sources(s_test)

    note = None
    if dataset in LABELLED:
        target = u_test["label"].fillna(0).astype(int) == 1
        target_label = "REAL"
    elif dataset == "openssh":
        from logpulse.eval.evaluator import pseudo_labels_openssh
        counts = pd.read_parquet(out_dir / "counts.parquet").set_index("unit_id").loc[units.index]
        templates = pd.read_parquet(out_dir / "templates.parquet")
        y_pseudo, rule = pseudo_labels_openssh(units, counts, templates)
        target = y_pseudo.loc[u_test.index].astype(int) == 1
        target_label = "PSEUDO"
        note = f"PSEUDO independent rule target: {rule}"
    else:
        an = pd.read_parquet(out_dir / "anomalies.parquet")
        high_ids = set(an.loc[an["severity"] == "High", "unit_id"])
        target = pd.Series(u_test.index.isin(high_ids), index=u_test.index)
        target_label = "PROXY"
        note = (
            "PROXY target = first window of a detector High-severity burst; "
            "derived from the same detectors and therefore circular."
        )

    return evaluate_early_warning_frames(
        units=u_test,
        flags=flags,
        target=target,
        window_s=window_s,
        target_label=target_label,
        config=EarlyWarningConfig(horizon_windows=horizon_windows),
        note=note,
    )
