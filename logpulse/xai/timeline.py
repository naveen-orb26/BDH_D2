"""Time grid + event timeline for one dataset (Day 2, design v2 §4.1).

Every Day 2 tool (incidents, causal, Hawkes, prediction) works on the same regular time grid, so their numbers line up:
  - window datasets: the Day 1 unit window, unless that gives more than MAX_STEPS steps; then the smallest of
    GRID_CANDIDATES that fits (Windows 5 s -> 60 s, Proxifier 5 s -> 300 s);
  - HDFS (sessions): 60 s buckets of event time.
Empty steps are kept as zero rows: "nothing happened" is information for Granger and the hazard model.

grid.parquet (one row per step): step, start, split, n_lines, n_error, n_high, n_medium, + one column per tracked
event type (the TRACK most frequent in train+val, plus every event type that drives an anomaly).
"""
import json

import numpy as np
import pandas as pd

from logpulse.common.config import artifacts, processed
from logpulse.detect.features import _events_view, split_of
from logpulse.ingest.store import connect, read_table

MAX_STEPS = 100_000
GRID_CANDIDATES = [60, 300, 600, 1800, 3600]
HDFS_GRID_S = 60
TRACK = 30                  # most frequent event types kept as columns (prediction features)


def grid_seconds(dataset: str) -> int:
    chunk = json.loads((artifacts(dataset) / "chunking.json").read_text())
    if chunk["unit_type"] == "session":
        return HDFS_GRID_S
    prof = json.loads((processed(dataset) / "profile.json").read_text())
    span = (pd.Timestamp(prof["time_end"]) - pd.Timestamp(prof["time_start"])).total_seconds()
    w = int(chunk["window_s"])
    if span / w <= MAX_STEPS:
        return w
    return next(g for g in GRID_CANDIDATES if g >= w and span / g <= MAX_STEPS)


def focus_types(evidence: pd.DataFrame) -> pd.Series:
    """anomaly evidence_id -> the event types named in its 'template' evidence (top excess + new types)."""
    t = evidence[evidence["kind"] == "template"]
    return pd.Series([r.split("templates=")[1].split(",") for r in t["ref"]], index=t["evidence_id"].values)


def anomaly_focus(dataset: str) -> pd.DataFrame:
    """anomalies + their focus event types (list) + grid step start."""
    an = read_table(dataset, "anomalies")
    ft = focus_types(read_table(dataset, "evidence"))
    an["focus"] = [next((ft[e] for e in ids if e in ft.index), []) for ids in an["evidence_ids"]]
    return an


def build_grid(dataset: str) -> pd.DataFrame:
    g = grid_seconds(dataset)
    cuts = json.loads((artifacts(dataset) / "split.json").read_text())
    an = anomaly_focus(dataset)
    an["step_start"] = pd.to_datetime(an["start"]).dt.floor(f"{g}s")

    con = connect()
    _events_view(con, dataset)
    base = con.execute(f"""SELECT time_bucket(INTERVAL '{g} seconds', ts) AS start, count(*) AS n_lines,
                                  sum(is_error) AS n_error FROM ev WHERE ts IS NOT NULL GROUP BY 1""").df()
    trainval_end = pd.Timestamp(cuts["val_end"])
    freq = con.execute("SELECT template_id, count(*) AS n FROM ev WHERE ts < ? GROUP BY 1 ORDER BY n DESC, template_id",
                       [trainval_end]).df()
    drivers = pd.Series([t for f in an.loc[an["severity"] != "Low", "focus"] for t in f]).value_counts()
    ok = set(freq.loc[freq["n"] >= 20, "template_id"])
    tracked = list(dict.fromkeys(list(freq["template_id"].head(TRACK)) + [t for t in drivers.index if t in ok]))
    long = con.execute(f"""SELECT time_bucket(INTERVAL '{g} seconds', ts) AS start, template_id, count(*) AS n
                           FROM ev WHERE ts IS NOT NULL AND template_id IN (SELECT unnest(?)) GROUP BY ALL""",
                       [tracked]).df()
    con.close()

    full = pd.date_range(base["start"].min(), base["start"].max(), freq=f"{g}s")
    grid = pd.DataFrame({"start": full})
    grid = grid.merge(base, on="start", how="left").fillna({"n_lines": 0, "n_error": 0})
    for sev, col in [("High", "n_high"), ("Medium", "n_medium")]:
        c = an[an["severity"] == sev].groupby("step_start").size()
        grid[col] = grid["start"].map(c).fillna(0)
    wide = long.pivot_table(index="start", columns="template_id", values="n", aggfunc="sum", fill_value=0)
    wide = wide.reindex(index=full, columns=tracked, fill_value=0)
    grid = pd.concat([grid.reset_index(drop=True), wide.reset_index(drop=True)], axis=1)
    num = [c for c in grid.columns if c != "start"]
    grid[num] = grid[num].astype("int32")
    head = pd.DataFrame({"step": np.arange(len(grid), dtype="int32"), "start": grid["start"],
                         "split": split_of(grid["start"], cuts).values})
    grid = pd.concat([head, grid.drop(columns="start")], axis=1)
    grid.to_parquet(processed(dataset) / "grid.parquet", index=False)
    meta = {"grid_s": g, "n_steps": len(grid), "tracked": tracked,
            "steps_per_split": grid["split"].value_counts().reindex(["train", "val", "test"]).to_dict(),
            "rule": "window datasets: unit window if <= 100k steps else smallest of 60/300/600/1800/3600 s; HDFS 60 s"}
    (artifacts(dataset) / "grid.json").write_text(json.dumps(meta, indent=2))
    print(f"[{dataset}] grid: {len(grid):,} steps of {g} s ({meta['steps_per_split']}), {len(tracked)} tracked event types")
    return grid


def timeline(dataset: str, top_types: int = 5) -> pd.DataFrame:
    """Incidents and the event types around them, in time order (for the agents and the UI)."""
    inc = read_table(dataset, "incidents")
    tpl = read_table(dataset, "templates", columns=["template_id", "name"]).set_index("template_id")["name"]
    inc = inc.sort_values("start")
    inc["event_types"] = [[f"{t} '{tpl.get(t, '')}'" for t in ts[:top_types]] for ts in inc["top_event_types"]]
    return inc[["incident_id", "start", "end", "split", "max_severity", "n_anomalies", "event_types", "evidence_ids"]]
