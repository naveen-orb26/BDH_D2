"""E1 Early-warning scoring per failure EPISODE, not per window (design v2 §4.1).

Day 1's window-level early-signal number hid the real question: "before each failure, did we warn in time, and how
often did we cry wolf?" Inputs are per grid step:
  alarm[t]  our warning at step t (bool)
  fail[t]   step t is part of a failure episode (bool); an episode = consecutive failing steps (gap <= 1 step)
Metrics (only for episodes with a full horizon of history inside the scored range):
  early_recall      share of episodes with >= 1 alarm in the H steps before they start
  median_lead_min   start - first alarm in that window
  false_alarms_day  alarms with no episode starting within the next H steps (and not during an episode), per day
  alarm_rate        alarms / steps that are not failing
Baselines, always printed beside:
  chance       random alarms at the same alarm rate: expected recall 1 - (1 - rate)^H
  persistence  "alarm when Day 1 already flags this step High" (what we had without prediction)
"""
import numpy as np
import pandas as pd


def episodes(fail: np.ndarray, max_gap: int = 1) -> np.ndarray:
    """start step of every episode."""
    idx = np.flatnonzero(fail)
    if len(idx) == 0:
        return idx
    new = np.r_[True, np.diff(idx) > max_gap + 1]
    return idx[new]


def score(alarm: np.ndarray, fail: np.ndarray, H: int, step_s: int, mask: np.ndarray | None = None) -> dict:
    alarm, fail = np.asarray(alarm, bool), np.asarray(fail, bool)
    mask = np.ones(len(alarm), bool) if mask is None else np.asarray(mask, bool)
    lo, hi = np.flatnonzero(mask)[[0, -1]]
    starts = [s for s in episodes(fail) if lo + H <= s <= hi]
    leads = []
    for s in starts:
        w = np.flatnonzero(alarm[s - H:s])
        if len(w):
            leads.append((H - w[0]) * step_s / 60)
    upcoming = np.zeros(len(alarm), bool)          # an episode starts within (t, t+H]
    for s in episodes(fail):
        upcoming[max(0, s - H):s] = True
    scored = mask & ~fail
    fa = alarm & scored & ~upcoming
    days = scored.sum() * step_s / 86400
    rate = float(alarm[scored].mean()) if scored.any() else 0.0
    recall = len(leads) / len(starts) if starts else float("nan")
    chance = 1 - (1 - rate) ** H
    return {"episodes": len(starts), "early_recall": round(recall, 3) if starts else None,
            "median_lead_min": round(float(np.median(leads)), 1) if leads else None,
            "false_alarms_day": round(float(fa.sum() / days), 2) if days else None,
            "alarm_rate": round(rate, 4), "chance_recall": round(chance, 3),
            "lift_vs_chance": round(recall / chance, 2) if starts and chance > 0 else None}


def compare(alarms: dict[str, np.ndarray], fail: np.ndarray, H: int, step_s: int, mask: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({name: score(a, fail, H, step_s, mask) for name, a in alarms.items()}).T
