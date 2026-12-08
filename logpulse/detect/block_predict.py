"""Target 2 (HDFS, sessions): predict a block's failure from its FIRST N events (defined 8 Dec before any result).

HDFS is organised by block, not by time: its failures do not come in bursts (2-3% of blocks every minute), so
"will a failure start in the next hour?" is the wrong question there. The right one for an operator is:
"after the first few events of this block, will it fail?"

  prediction moment  the N-th event of the block (N from PREFIXES, chosen on validation by F1)
  eligible blocks    blocks with more than N events (the block is still running when we warn)
  features           counts of each event type in the prefix + prefix duration + number of distinct types
  model              LightGBM (seed 42), trained on the TRAIN split, threshold = best F1 on VAL, scored on TEST
  early              an anomalous block whose first warning/error line comes AFTER the prefix (or never):
                     the warning really came first. lead = minutes from the prefix end to that first warning/error
                     line, or to the block's last event if it never logs one.
  baselines          "the prefix already contains a warning/error line" rule; chance (random alarms, same rate)
Chronological split per block (units.parquet). Labels are REAL (anomaly_label.csv).
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score

from logpulse.common.config import SEED, artifacts, processed
from logpulse.detect.features import _events_view
from logpulse.ingest.store import connect, read_table

PREFIXES = [3, 5, 8, 10]


def block_events(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """first max(PREFIXES) events of every block (long) + per-block summary."""
    con = connect()
    _events_view(con, dataset)
    con.execute("""CREATE TABLE x AS SELECT unnest(string_split(session_id, ',')) AS unit_id, ts, line_no,
                   template_id, (is_error = 1 OR is_warn = 1) AS bad FROM ev WHERE session_id IS NOT NULL""")
    con.execute("CREATE TABLE r AS SELECT *, row_number() OVER (PARTITION BY unit_id ORDER BY ts, line_no) AS k FROM x")
    head = con.execute(f"SELECT unit_id, k, ts, template_id FROM r WHERE k <= {max(PREFIXES)}").df()
    summ = con.execute("""SELECT unit_id, count(*) AS n, max(ts) AS t_last,
                          min(CASE WHEN bad THEN k END) AS first_bad_k, min(CASE WHEN bad THEN ts END) AS t_bad
                          FROM r GROUP BY unit_id""").df()
    con.close()
    return head, summ


def prefix_features(head: pd.DataFrame, N: int, types: list[str]) -> pd.DataFrame:
    h = head[head["k"] <= N]
    h = h.sort_values(["unit_id", "k"])
    X = h.pivot_table(index="unit_id", columns="template_id", values="k", aggfunc="count", fill_value=0)
    X = X.reindex(columns=types, fill_value=0)
    g = h.groupby("unit_id")["ts"]
    X["prefix_s"] = (g.max() - g.min()).dt.total_seconds()
    X["n_distinct"] = h.groupby("unit_id")["template_id"].nunique()
    X["t_prefix_end"] = g.max()
    return X


def metrics(y, p, alarm) -> dict:
    return {"precision": round(precision_score(y, alarm, zero_division=0), 3),
            "recall": round(recall_score(y, alarm, zero_division=0), 3),
            "f1": round(f1_score(y, alarm, zero_division=0), 3), "mcc": round(matthews_corrcoef(y, alarm), 3),
            "pr_auc": round(average_precision_score(y, p), 4) if p is not None else None,
            "alarm_rate": round(float(np.mean(alarm)), 4)}


def run_block_prediction(dataset: str = "hdfs") -> dict:
    t0 = time.time()
    head, summ = block_events(dataset)
    units = read_table(dataset, "units", columns=["unit_id", "label", "split"])
    summ = summ.merge(units, on="unit_id")
    types = sorted(head["template_id"].unique(), key=lambda t: (t[0], int(t[1:])))
    res = {"dataset": dataset, "target": "block fails, predicted from its first N events", "labels": "REAL",
           "per_prefix": {}}
    best = None
    for N in PREFIXES:
        X = prefix_features(head, N, types)
        d = summ[summ["n"] > N].set_index("unit_id").join(X, how="inner").sort_index()   # fixed row order:
        # DuckDB returns rows in any order and LightGBM is sensitive to it -> sort, so a rerun diffs to zero
        d["y"] = d["label"].fillna(0).astype(int)
        d["prefix_bad"] = d["first_bad_k"].notna() & (d["first_bad_k"] <= N)
        cols = types + ["prefix_s", "n_distinct"]
        tr, va, te = (d[d["split"] == s] for s in ["train", "val", "test"])
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                               random_state=SEED, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
        m.fit(tr[cols], tr["y"])
        pv, pt = m.predict_proba(va[cols])[:, 1], m.predict_proba(te[cols])[:, 1]
        grid = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 200)))
        thr = float(max(grid, key=lambda t: (f1_score(va["y"], pv >= t, zero_division=0), -t)))
        val_f1 = f1_score(va["y"], pv >= thr, zero_division=0)
        alarm = pt >= thr
        early = te["y"].eq(1) & ~te["prefix_bad"]                      # anomalous, no warning/error in the prefix yet
        t_target = te["t_bad"].where(te["t_bad"].notna() & ~te["prefix_bad"], te["t_last"])
        lead = (t_target - te["t_prefix_end"]).dt.total_seconds() / 60
        caught_early = early & alarm
        rule = te["prefix_bad"].to_numpy()
        rate = float(alarm.mean())
        r = {"N": N, "eligible_blocks": {"train": len(tr), "val": len(va), "test": len(te)},
             "anomalous_test": int(te["y"].sum()), "threshold": round(thr, 4), "val_f1": round(val_f1, 3),
             "test_base_rate": round(float(te["y"].mean()), 4),
             "precision_vs_base_rate": round(precision_score(te["y"], alarm, zero_division=0) / max(te["y"].mean(), 1e-9), 1),
             "test": metrics(te["y"], pt, alarm),
             "baseline_prefix_has_warning": metrics(te["y"], None, rule),
             "early": {"anomalous_without_warning_in_prefix": int(early.sum()),
                       "caught_before_any_warning": int(caught_early.sum()),
                       "early_recall": round(caught_early.sum() / max(early.sum(), 1), 3),
                       "median_lead_min": round(float(lead[caught_early].median()), 1) if caught_early.any() else None,
                       "p25_lead_min": round(float(lead[caught_early].quantile(0.25)), 1) if caught_early.any() else None,
                       "rule_early_recall": 0.0,      # the rule cannot fire before a warning exists, by definition
                       "chance_early_recall": round(rate, 4)}}
        res["per_prefix"][N] = r
        if best is None or val_f1 > res["per_prefix"][best]["val_f1"]:
            best = N
            keep = te.assign(p=pt.round(4), alarm=alarm, early=early, lead_min=lead.round(1))[
                ["split", "y", "p", "alarm", "early", "prefix_bad", "lead_min"]].reset_index()
        print(f"[{dataset}] block prefix N={N}: test F1 {r['test']['f1']} (P {r['test']['precision']}, "
              f"R {r['test']['recall']}, MCC {r['test']['mcc']}); early recall {r['early']['early_recall']} "
              f"of {r['early']['anomalous_without_warning_in_prefix']} blocks, median lead {r['early']['median_lead_min']} min; "
              f"rule F1 {r['baseline_prefix_has_warning']['f1']}")
    res["recommended_prefix"] = best
    res["recommended_by"] = "best validation F1"
    res["seconds"] = round(time.time() - t0, 1)
    keep.to_parquet(processed(dataset) / "block_risk.parquet", index=False)
    (artifacts(dataset) / "block_prediction.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"[{dataset}] block prediction: recommended N={best} (val F1); {res['seconds']} s")
    return res
