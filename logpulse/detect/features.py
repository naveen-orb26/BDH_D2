"""Chunking: events -> units.parquet + counts.parquet (+ baseline) for one dataset.

A unit is a session (HDFS block ID) or a time window (all other datasets). counts.parquet has one row per unit
and one column per event type: everything downstream uses this table, and it looks the same for all 6 systems.
The window size is chosen so that every split has enough non-empty units.
"""
import json

import numpy as np
import pandas as pd

from logpulse.common.config import LABELLED, artifacts, processed
from logpulse.ingest.store import connect

ERROR_LEVELS = ("ERROR", "FATAL", "SEVERE", "FAILURE", "CRITICAL", "CRIT", "EMERG", "ALERT")
WARN_LEVELS = ("WARN",)
WINDOW_CANDIDATES = [3600, 1800, 900, 600, 300, 60, 30, 15, 10, 5]   # seconds, largest first
MIN_UNITS_PER_SPLIT = 200
MAX_ANOMALY_RATIO = 0.10      # labelled sets: a window flag should still be rare (<= 10% of units in every split)
SESSION_DATASETS = {"hdfs"}
METRICS = ["n_lines", "n_error", "n_warn", "error_rate", "warn_rate", "n_new_templates"]


def _events_view(con, dataset: str) -> None:
    ev = (processed(dataset) / "events.parquet").as_posix()
    tp = (processed(dataset) / "templates.parquet").as_posix()
    con.execute(f"""CREATE OR REPLACE VIEW ev AS
        SELECT e.line_no, e.ts, e.template_id, e.session_id, e.label,
               (coalesce(e.level IN {ERROR_LEVELS}, false) OR t.category = 'error')::INT AS is_error,
               (coalesce(e.level IN {WARN_LEVELS}, false) OR t.category IN ('warning', 'timeout'))::INT AS is_warn,
               (e.template_id LIKE 'N%') AS is_new
        FROM read_parquet('{ev}') e JOIN read_parquet('{tp}') t USING (template_id)""")


def split_of(start: pd.Series, cuts: dict) -> pd.Series:
    t60, t80 = pd.Timestamp(cuts["train_end"]), pd.Timestamp(cuts["val_end"])
    return pd.Series(np.where(start < t60, "train", np.where(start < t80, "val", "test")), index=start.index)


def choose_window(con, cuts: dict) -> tuple[int, pd.DataFrame]:
    rows = []
    for w in WINDOW_CANDIDATES:
        df = con.execute(f"SELECT time_bucket(INTERVAL '{w} seconds', ts) AS start, max(label) AS label "
                         f"FROM ev GROUP BY 1").df()
        sp = split_of(df["start"], cuts)
        row = {"window_s": w, **sp.value_counts().reindex(["train", "val", "test"], fill_value=0).to_dict()}
        if df["label"].notna().any():
            row.update({f"anom_{s}": int(df.loc[sp == s, "label"].sum()) for s in ["train", "val", "test"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    ok = (table[["train", "val", "test"]] >= MIN_UNITS_PER_SPLIT).all(axis=1)
    if "anom_train" in table:
        for s in ["train", "val", "test"]:
            table[f"ratio_{s}"] = (table[f"anom_{s}"] / table[s]).round(3)
        ok &= (table[["ratio_train", "ratio_val", "ratio_test"]] <= MAX_ANOMALY_RATIO).all(axis=1)
    ok = table[ok]
    chosen = int(ok["window_s"].iloc[0]) if len(ok) else int(WINDOW_CANDIDATES[-1])
    return chosen, table


def build_units(dataset: str) -> dict:
    art = artifacts(dataset)
    cuts = json.loads((art / "split.json").read_text())
    con = connect()
    _events_view(con, dataset)
    if dataset in SESSION_DATASETS:
        unit_type, window = "session", None
        con.execute("""CREATE OR REPLACE VIEW x AS
            SELECT unnest(string_split(session_id, ',')) AS unit_id, ts, template_id, is_error, is_warn, is_new, label
            FROM ev WHERE session_id IS NOT NULL""")
        units = con.execute("""SELECT unit_id, min(ts) AS start, max(ts) AS "end", count(*) AS n_lines,
                sum(is_error) AS n_error, sum(is_warn) AS n_warn,
                count(DISTINCT CASE WHEN is_new THEN template_id END) AS n_new_templates
                FROM x GROUP BY unit_id""").df()
        from logpulse.ingest.adapters.hdfs import load_block_labels
        labs = load_block_labels()
        units["label"] = units["unit_id"].map(labs).astype("Int8")
        long = con.execute("SELECT unit_id, template_id, count(*) AS n FROM x GROUP BY ALL").df()
        table = None
    else:
        unit_type = "window"
        window, table = choose_window(con, cuts)
        print(f"[{dataset}] non-empty units per split for each window size (min {MIN_UNITS_PER_SPLIT} each"
              + (f", anomaly ratio <= {MAX_ANOMALY_RATIO}" if dataset in LABELLED else "") + "):")
        print(table.to_string(index=False))
        print(f"[{dataset}] chosen window: {window} s")
        con.execute(f"""CREATE OR REPLACE VIEW x AS
            SELECT 'W' || strftime(time_bucket(INTERVAL '{window} seconds', ts), '%Y%m%dT%H%M%S') AS unit_id,
                   time_bucket(INTERVAL '{window} seconds', ts) AS start, ts, template_id, is_error, is_warn, is_new, label
            FROM ev""")
        units = con.execute(f"""SELECT unit_id, min(start) AS start, min(start) + INTERVAL '{window} seconds' AS "end",
                count(*) AS n_lines, sum(is_error) AS n_error, sum(is_warn) AS n_warn,
                count(DISTINCT CASE WHEN is_new THEN template_id END) AS n_new_templates,
                CAST(max(label) AS TINYINT) AS label
                FROM x GROUP BY unit_id""").df()
        units["label"] = units["label"].astype("Int8") if dataset in LABELLED else pd.array([pd.NA] * len(units), "Int8")
        long = con.execute("SELECT unit_id, template_id, count(*) AS n FROM x GROUP BY ALL").df()
    con.close()

    units["unit_type"] = unit_type
    units["split"] = split_of(units["start"], cuts)
    for c in ["n_lines", "n_error", "n_warn", "n_new_templates"]:
        units[c] = units[c].astype("int64")
    units = units.sort_values(["start", "unit_id"]).reset_index(drop=True)
    units = units[["unit_id", "unit_type", "start", "end", "n_lines", "n_error", "n_warn", "n_new_templates",
                   "label", "split"]]

    counts = long.pivot_table(index="unit_id", columns="template_id", values="n", fill_value=0, aggfunc="sum")
    cols = sorted(counts.columns, key=lambda t: (t[0], int(t[1:])))
    counts = counts.reindex(index=units["unit_id"], columns=cols, fill_value=0).astype("int32").reset_index()

    out = processed(dataset)
    units.to_parquet(out / "units.parquet", index=False)
    counts.to_parquet(out / "counts.parquet", index=False)

    # ---- baseline: what "normal" looks like, learned on the train split only ----
    tr = units[units["split"] == "train"].copy()
    tr["error_rate"] = tr["n_error"] / tr["n_lines"]
    tr["warn_rate"] = tr["n_warn"] / tr["n_lines"]
    base = {m: {"median": float(tr[m].median()), "mad": float((tr[m] - tr[m].median()).abs().median()),
                "mean": float(tr[m].mean()), "p95": float(tr[m].quantile(0.95))} for m in METRICS}
    ctr = counts.set_index("unit_id").loc[tr["unit_id"]]
    bt = pd.DataFrame({"template_id": ctr.columns, "train_median": ctr.median().values, "train_mean": ctr.mean().values,
                       "train_p95": ctr.quantile(0.95).values, "train_presence": (ctr > 0).mean().values})
    bt.to_parquet(art / "baseline_templates.parquet", index=False)
    per_split = units.groupby("split").agg(units=("unit_id", "size"), lines=("n_lines", "sum"),
                                           anomalous=("label", "sum")).reindex(["train", "val", "test"])
    per_split["anomaly_ratio"] = (per_split["anomalous"] / per_split["units"]).round(4)
    if dataset not in LABELLED:        # no labels: do not print a fake 0
        per_split = per_split.drop(columns=["anomalous", "anomaly_ratio"])
    chunk = {"unit_type": unit_type, "window_s": window, "n_units": len(units), "n_templates": len(cols),
             "per_split": per_split.astype(object).where(per_split.notna(), None).to_dict("index"),
             "window_table": None if table is None else table.to_dict("records"),
             "baseline_learned_on": "all train-split units (labels not used)",
             "baseline": base}
    (art / "chunking.json").write_text(json.dumps(chunk, indent=2, default=str))
    print(f"[{dataset}] units: {len(units):,} {unit_type}s x {len(cols)} event types")
    print(per_split.to_string())
    return chunk
