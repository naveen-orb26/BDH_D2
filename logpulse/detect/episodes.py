"""Failure episodes on the shared time grid: what the Day 2 predictors try to warn about (design v2 §4.1).

  labelled windows (BGL)  a step fails if any labelled-anomalous unit starts in it                      REAL labels
  HDFS (sessions)         a step fails if its share of anomalous blocks is >= the train 95th percentile
                          and >= 3 anomalous blocks (a share: HDFS traffic is much heavier early on)     REAL labels
  unlabelled              a step fails if it has >= 1 High flag from the Day 1 detectors        UNSUPERVISED (flags)
An episode = consecutive failing steps (gap <= 1 step).
"""
import numpy as np
import pandas as pd

from logpulse.common.config import LABELLED
from logpulse.ingest.store import read_table

MIN_ANOMALOUS_BLOCKS = 3
MIN_CAL_STEPS = 200


def fit_and_calibration(grid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    """Which steps fit a model and which set its thresholds.
    Normally fit = train, calibration = val. Our split is by LINE count, so on bursty logs the val split can be tiny
    (Windows: 5 steps, Proxifier: 46). Then calibration = val + the last 20% of train steps, fit = the rest of train."""
    split = grid["split"].to_numpy()
    tr, va = split == "train", split == "val"
    if va.sum() >= MIN_CAL_STEPS:
        return tr, va, "fit on train, calibrate on val"
    idx = np.flatnonzero(tr)
    cut = idx[int(len(idx) * 0.8)]
    cal = va | (tr & (np.arange(len(grid)) >= cut))
    return tr & ~cal, cal, (f"val has only {int(va.sum())} steps (< {MIN_CAL_STEPS}): calibrate on val + last 20% "
                            "of train, fit on the first 80% of train")


def step_index(starts: pd.Series, grid: pd.DataFrame, g: int) -> np.ndarray:
    return ((pd.to_datetime(starts).dt.floor(f"{g}s") - grid["start"].iloc[0]).dt.total_seconds() // g).astype(int).to_numpy()


def failure_steps(dataset: str, grid: pd.DataFrame) -> tuple[np.ndarray, str, str]:
    g = int((grid["start"].iloc[1] - grid["start"].iloc[0]).total_seconds())
    n = len(grid)
    if dataset not in LABELLED:
        return (grid["n_high"] > 0).to_numpy(), "UNSUPERVISED", "step has >= 1 High flag (Day 1 detectors), no labels"
    u = read_table(dataset, "units", columns=["unit_type", "start", "label"])
    s = step_index(u["start"], grid, g)
    lab = u["label"].fillna(0).astype(int).to_numpy()
    bad = np.bincount(s, weights=lab, minlength=n)[:n]
    if u["unit_type"].iloc[0] != "session":
        return bad > 0, "REAL", "step contains a labelled-anomalous window"
    tot = np.bincount(s, minlength=n)[:n]
    share = bad / np.maximum(tot, 1)
    thr = float(np.quantile(share[(grid["split"] == "train").to_numpy()], 0.95))
    fail = (share >= thr) & (bad >= MIN_ANOMALOUS_BLOCKS)
    return fail, "REAL", f"share of anomalous blocks >= {thr:.3f} (train p95) and >= {MIN_ANOMALOUS_BLOCKS} blocks"


MAJOR_MIN_STEPS = 3      # BGL: 3 x 5 min = a failure lasting >= 15 min (fixed 8 Dec before any result was seen)


def major_only(fail: np.ndarray, min_steps: int = MAJOR_MIN_STEPS, max_gap: int = 1) -> np.ndarray:
    """Keep only episodes with >= min_steps failing steps. Shorter blips count as 'no failure': an alarm before a
    blip is a false alarm for this target, because a blip is not worth waking someone up for."""
    idx = np.flatnonzero(fail)
    out = np.zeros(len(fail), bool)
    if len(idx) == 0:
        return out
    run_id = np.cumsum(np.r_[True, np.diff(idx) > max_gap + 1])
    for r in np.unique(run_id):
        steps = idx[run_id == r]
        if len(steps) >= min_steps:
            out[steps[0]:steps[-1] + 1] = True
    return out
