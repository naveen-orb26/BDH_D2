"""Evaluation on the TEST split only (thresholds were frozen on validation).

Labelled (HDFS, BGL): precision, recall, F1, MCC, false alarms per day, PR-AUC per detector and for the vote.
Unlabelled: detection rate of SYNTHETIC anomalies injected into test units (eval/inject.py),
plus OpenSSH rule PSEUDO-labels (failed-login bursts). Never reported as real accuracy.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score

from logpulse.common.config import LABELLED, artifacts, processed


def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None, test_days: float) -> dict:
    fp = int(((pred == 1) & (y == 0)).sum())
    out = {"precision": round(precision_score(y, pred, zero_division=0), 4),
           "recall": round(recall_score(y, pred, zero_division=0), 4),
           "f1": round(f1_score(y, pred, zero_division=0), 4),
           "mcc": round(matthews_corrcoef(y, pred), 4) if len(np.unique(pred)) > 1 else 0.0,
           "flagged": int(pred.sum()), "false_alarms": fp,
           "false_alarms_per_day": round(fp / test_days, 2) if test_days > 0 else None}
    if score is not None and len(np.unique(y)) == 2:
        out["pr_auc"] = round(average_precision_score(y, score), 4)
    return out


def vote_columns(sc: pd.DataFrame, dets: list[str]) -> dict[str, np.ndarray]:
    fired = sc[[f"fired_{d}" for d in dets]].astype(int)
    unsup = [f"fired_{d}" for d in dets if d != "SUP"]
    return {"vote_any_unsupervised": (sc[unsup].sum(axis=1) >= 1).astype(int).to_numpy(),
            "vote_2plus_unsupervised": (sc[unsup].sum(axis=1) >= 2).astype(int).to_numpy(),
            "vote_any_all": (fired.sum(axis=1) >= 1).astype(int).to_numpy()}


def evaluate_labelled(dataset: str, sc: pd.DataFrame, units: pd.DataFrame, dets: list[str]) -> dict:
    test = sc["split"] == "test"
    t = sc[test]
    u = units[units["split"] == "test"]
    days = (u["end"].max() - u["start"].min()).total_seconds() / 86400
    y = t["label"].astype(int).to_numpy()
    res = {"mode": "labelled (real labels)", "test_units": int(len(t)), "test_anomalous": int(y.sum()),
           "test_days": round(days, 2), "detectors": {}}
    for d in dets:
        res["detectors"][d] = metrics(y, t[f"fired_{d}"].astype(int).to_numpy(),
                                      None if d == "D1" else t[d].to_numpy(), days)
    for name, pred in vote_columns(t, dets).items():
        res["detectors"][name] = metrics(y, pred, None, days)
    return res


def pseudo_labels_openssh(units: pd.DataFrame, counts: pd.DataFrame, templates: pd.DataFrame) -> tuple[pd.Series, str]:
    """Rule pseudo-label: a window is a failed-login burst if its failed-login lines exceed the 95th percentile
    of train windows AND are at least 20. Failed-login event types = templates mentioning failed password /
    authentication failure / invalid user."""
    fl = templates[templates["text"].str.contains("Failed password|authentication failure|Invalid user", case=False)]
    cols = [c for c in fl["template_id"] if c in counts.columns]
    n = counts[cols].sum(axis=1)
    thr = max(float(n[units["split"] == "train"].quantile(0.95)), 20.0)
    rule = f"failed-login lines ({','.join(cols)}) per window >= max(train p95, 20) = {thr:.0f}"
    return (n >= thr).astype(int), rule


def evaluate(dataset: str) -> dict:
    from logpulse.eval.early_warning import evaluate_early_warning
    from logpulse.eval.inject import run_injection
    out, art = processed(dataset), artifacts(dataset)
    sc = pd.read_parquet(out / "scores.parquet")
    units = pd.read_parquet(out / "units.parquet")
    dets = json.loads((art / "manifest.json").read_text())["detectors"]
    res = {"dataset": dataset, "split_rule": "chronological 60/20/20 by line time; thresholds chosen on val; "
                                            "numbers below are on TEST only"}
    if dataset in LABELLED:
        res["labelled"] = evaluate_labelled(dataset, sc, units, dets)
    res["synthetic"] = run_injection(dataset)
    if dataset == "openssh":
        counts = pd.read_parquet(out / "counts.parquet").set_index("unit_id")
        templates = pd.read_parquet(out / "templates.parquet")
        u = units.set_index("unit_id")
        y, rule = pseudo_labels_openssh(u, counts.loc[u.index], templates)
        sc_i = sc.set_index("unit_id").loc[u.index]
        test = (u["split"] == "test").to_numpy()
        days = (u.loc[test, "end"].max() - u.loc[test, "start"].min()).total_seconds() / 86400
        yt = y[test].to_numpy()
        pr = {"mode": "PSEUDO-labels from a rule (not real ground truth)", "rule": rule,
              "test_units": int(test.sum()), "test_pseudo_positive": int(yt.sum()), "detectors": {}}
        for d in dets:
            pr["detectors"][d] = metrics(yt, sc_i.loc[test, f"fired_{d}"].astype(int).to_numpy(),
                                         None if d == "D1" else sc_i.loc[test, d].to_numpy(), days)
        for name, pred in vote_columns(sc_i[test], dets).items():
            pr["detectors"][name] = metrics(yt, pred, None, days)
        res["pseudo"] = pr
    res["early_warning"] = evaluate_early_warning(dataset)
    (out / "evaluation.json").write_text(json.dumps(res, indent=2))
    print_summary(res)
    return res


def print_summary(res: dict) -> None:
    ds = res["dataset"]
    for key in ["labelled", "pseudo"]:
        if key in res:
            r = res[key]
            print(f"[{ds}] {r['mode']}: test units {r['test_units']}")
            for d, m in r["detectors"].items():
                print(f"    {d:<24} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} MCC={m['mcc']:.3f} "
                      f"PR-AUC={m.get('pr_auc', float('nan')):.3f} flagged={m['flagged']} FA/day={m['false_alarms_per_day']}")
    s = res["synthetic"]
    print(f"[{ds}] SYNTHETIC injection ({s['per_kind_n']} test units per kind): "
          + ", ".join(f"{k}={v['vote_any_unsupervised']:.2f}" for k, v in s["detection_rate"].items())
          + f"; clean test units flagged: {s['clean_flag_rate']:.3f}")
    print(f"[{ds}]   error burst by size: " + ", ".join(f"{k}: {v:.2f}" for k, v in s["error_burst_by_size"].items()))
