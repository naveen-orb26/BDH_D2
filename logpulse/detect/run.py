"""Detection pipeline for one dataset.

1. Fit every registry detector on the TRAIN split (unsupervised ones ignore labels).
2. Score all units. Pick each threshold on the VALIDATION split, then freeze it (thresholds.json):
   labelled datasets -> the threshold with the best F1 on val; unlabelled -> the 99th percentile of val scores
   (D3 never below z = 3.5; D1 fires on any new line).
3. Vote: High = 2+ detectors or an error spike; Medium = 1 detector at >= 1.5x its threshold; Low = the rest.
4. Evidence for every anomaly: unit vs baseline, top event types, raw log line numbers.
   SHAP + counterfactual for the top anomalies.
Outputs: anomalies.parquet, evidence.parquet, scores.parquet, shap.parquet, counterfactual.parquet (+ artifacts).
"""
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from logpulse.common.config import (
    LABELLED,
    SEED,
    UNLABELLED_CALIBRATION,
    UNLABELLED_PERCENTILE,
    artifacts,
    processed,
)
from logpulse.common.ids import anomaly_id, evidence_id
from logpulse.detect import d3_spike, registry
from logpulse.detect.features import SESSION_DATASETS, _events_view
from logpulse.ingest.store import connect
from logpulse.xai import counterfactual, shap_explain

warnings.filterwarnings("ignore", message=".*TreeExplainer shap values output has changed.*")
TOP_EXPLAIN = 200          # SHAP + counterfactual: top 100 overall + top 100 in the test split
LINES_PER_ANOMALY = 10
SEV_RANK = {"High": 0, "Medium": 1, "Low": 2}


def load_inputs(dataset: str):
    units = pd.read_parquet(processed(dataset) / "units.parquet").set_index("unit_id", drop=False)
    counts = pd.read_parquet(processed(dataset) / "counts.parquet").set_index("unit_id")
    counts = counts.loc[units.index]
    templates = pd.read_parquet(processed(dataset) / "templates.parquet").set_index("template_id")
    return units, counts, templates


def pick_threshold(
    name: str,
    s_val: pd.Series,
    y_val: pd.Series | None,
    s_calib: pd.Series | None = None,
    calibration: str = UNLABELLED_CALIBRATION,
    percentile: float = UNLABELLED_PERCENTILE,
) -> tuple[float, str]:
    if y_val is not None and y_val.nunique() == 2:
        qs = np.unique(np.quantile(s_val, np.linspace(0.0, 0.999, 400)))
        if name == "D1":                    # D1 counts new-event lines: at least 1 line must be new
            qs = np.unique(np.append(qs[qs >= 1], 1.0))
        if name == "D3":                    # a robust z below 3.5 is not a spike (MAD can be ~0, e.g. HDFS)
            qs = np.unique(np.append(qs[qs >= 3.5], 3.5))
        best = max(qs, key=lambda t: (f1_score(y_val, s_val >= t, zero_division=0), t))
        return float(best), "best F1 on validation labels" + (" (floor z=3.5)" if name == "D3" else "")
    if name == "D1":
        return 1.0, "fixed: any line of a new event type"
    target_scores = s_calib if s_calib is not None else s_val
    thr = float(np.quantile(target_scores, percentile))
    pct_label = f"{percentile * 100:g}th percentile"
    src_label = {"val": "validation scores", "train": "train scores", "cv_train_val": "train+val CV scores"}.get(
        calibration, calibration
    )
    if name == "D3":
        return max(thr, 3.5), f"{pct_label} of {src_label} (floor z=3.5)"
    return thr, f"{pct_label} of {src_label}"


def cv_train_val_scores(
    det_name: str,
    counts_tv: pd.DataFrame,
    units_tv: pd.DataFrame,
    units_all: pd.DataFrame,
    n_folds: int = 5,
    seed: int = SEED,
) -> pd.Series:
    """Out-of-fold detector scores across train+val (deterministic chronological blocks, never touching test)."""
    det = registry.DETECTORS[det_name]
    n = len(counts_tv)
    k = max(2, min(n_folds, n))
    idx_splits = np.array_split(np.arange(n), k)
    oof = pd.Series(index=counts_tv.index, dtype=float)
    for val_pos in idx_splits:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[val_pos] = False
        X_tr = counts_tv.iloc[tr_mask]
        u_tr = units_tv.iloc[tr_mask]
        X_va = counts_tv.iloc[val_pos]
        m = det.fit(X_tr, {"seed": seed, "units": units_all, "units_train": u_tr})
        if m is None:
            continue
        oof.iloc[val_pos] = det.score(m, X_va, {"seed": seed, "units": units_all}).to_numpy()
    return oof.dropna()


def fmt(x: float) -> str:
    return f"{x:.1f}" if abs(x - round(x)) > 1e-9 else f"{int(round(x))}"


def run_detection(
    dataset: str,
    calibration: str = UNLABELLED_CALIBRATION,
    percentile: float = UNLABELLED_PERCENTILE,
) -> pd.DataFrame:
    t0 = time.time()
    labelled = dataset in LABELLED
    units, counts, templates = load_inputs(dataset)
    art, out = artifacts(dataset), processed(dataset)
    base_t = pd.read_parquet(art / "baseline_templates.parquet").set_index("template_id")
    tr = units["split"] == "train"
    val = units["split"] == "val"
    tv = tr | val
    ctx = {"seed": SEED, "units": units, "units_train": units[tr]}

    # ---- 1-2: fit, score, thresholds ----
    models, scores, thresholds = {}, pd.DataFrame(index=units.index), {}
    y_val = units.loc[val, "label"].astype(int) if labelled else None
    for name in registry.available(labelled):
        det = registry.DETECTORS[name]
        m = det.fit(counts[tr], ctx)
        if m is None:
            print(f"  {name}: skipped (train split has a single class)")
            continue
        models[name] = m
        scores[name] = det.score(m, counts, ctx)
        s_calib = None
        if not labelled and name != "D1":
            if calibration == "train":
                s_calib = scores.loc[tr, name]
            elif calibration == "cv_train_val":
                s_calib = cv_train_val_scores(name, counts[tv], units[tv], units, seed=SEED)
            elif calibration != "val":
                raise ValueError(f"Unknown unlabelled calibration {calibration!r}")
        thr, how = pick_threshold(
            name, scores.loc[val, name], y_val,
            s_calib=s_calib, calibration=calibration, percentile=percentile,
        )
        thresholds[name] = {"threshold": thr, "chosen_by": how, "description": det.DESCRIPTION}
    z = d3_spike.zscores(models["D3"], units)
    scores = scores.join(z)
    fired = pd.DataFrame({n: scores[n] >= thresholds[n]["threshold"] for n in models}, index=units.index)
    error_spike = fired["D3"] & (z["z_n_error"] >= thresholds["D3"]["threshold"]) & (units["n_error"] > 0)
    ratio = pd.DataFrame({n: scores[n] / max(thresholds[n]["threshold"], 1e-9) for n in models}).clip(upper=10)

    sc = scores.copy()
    sc.insert(0, "unit_id", units.index)
    sc["split"], sc["label"] = units["split"], units["label"]
    for n in models:
        sc[f"fired_{n}"] = fired[n]
    sc["error_spike"] = error_spike
    sc.reset_index(drop=True).to_parquet(out / "scores.parquet", index=False)
    (art / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    with open(art / "models.pkl", "wb") as f:
        pickle.dump(models, f)

    # ---- 3: vote -> anomalies ----
    flagged = fired.any(axis=1)
    rows = []
    base = json.loads((art / "chunking.json").read_text())["baseline"]
    for uid in units.index[flagged]:
        dets = [n for n in models if fired.at[uid, n]]
        r = float(ratio.loc[uid, dets].max())
        if len(dets) >= 2 or error_spike[uid]:
            sev = "High"
        elif r >= 1.5:
            sev = "Medium"
        else:
            sev = "Low"
        u = units.loc[uid]
        parts = []
        if "D3" in dets:
            which = "error spike" if error_spike[uid] else "volume spike"
            parts.append(f"D3 {which}: {u.n_lines} lines (train median {fmt(base['n_lines']['median'])}), "
                         f"{u.n_error} errors (train median {fmt(base['n_error']['median'])})")
        if "D1" in dets:
            parts.append(f"D1: {u.n_new_templates} new event type(s), {fmt(scores.at[uid, 'D1'])} lines")
        for n, label in [("D2", "D2 unusual event mix"), ("D5", "D5 IsolationForest"), ("SUP", "SUP LightGBM")]:
            if n in dets:
                parts.append(f"{label}: score {scores.at[uid, n]:.3f} vs threshold {thresholds[n]['threshold']:.3f}")
        rows.append({"unit_id": uid, "start": u.start, "end": u.end, "detectors": dets, "score": round(r, 3),
                     "severity": sev, "reason": "; ".join(parts)})
    an = pd.DataFrame(rows)
    an.insert(0, "anomaly_id", [anomaly_id(dataset, r.unit_id, r.start, r.end, r.detectors) for r in an.itertuples()])
    an["_rank"], an["_n"] = an["severity"].map(SEV_RANK), an["detectors"].map(len)
    an = an.sort_values(["_rank", "_n", "score", "start"], ascending=[True, False, False, True])
    an = an.drop(columns=["_rank", "_n"])
    an = an.reset_index(drop=True)
    print(f"[{dataset}] {len(an):,} anomalies of {len(units):,} units: "
          + ", ".join(f"{k} {v}" for k, v in an["severity"].value_counts().items()))

    # ---- 4: evidence ----
    ev_rows, ev_ids = [], {a: [] for a in an["anomaly_id"]}

    def add(aid, kind, ref, summary):
        eid = evidence_id(dataset, aid, kind, ref)
        ev_rows.append({"evidence_id": eid, "kind": kind, "ref": ref, "summary": summary})
        ev_ids[aid].append(eid)

    focus = {}
    mean = base_t["train_mean"].reindex(counts.columns).fillna(0)
    for a in an.itertuples():
        u = units.loc[a.unit_id]
        add(a.anomaly_id, "window_stats", f"units.parquet:unit_id={a.unit_id}",
            f"{u.n_lines} lines (train median {fmt(base['n_lines']['median'])}), {u.n_error} errors "
            f"(train median {fmt(base['n_error']['median'])}), {u.n_warn} warnings, {u.n_new_templates} new event types")
        c = counts.loc[a.unit_id]
        excess = (c - mean)[c > 0].sort_values(ascending=False).head(3)
        new = [t for t in c.index[c > 0] if t.startswith("N")][:3]
        tops = list(dict.fromkeys(new + list(excess.index)))[:4]
        focus[a.unit_id] = tops
        desc = "; ".join(f"{t} '{templates.at[t, 'name']}' x{int(c[t])} (train mean {mean[t]:.1f})" for t in tops)
        add(a.anomaly_id, "template", f"counts.parquet:unit_id={a.unit_id}:templates={','.join(tops)}", desc)

    lines = collect_lines(dataset, an, focus)
    file_name = json.loads((art / "parse_stats.json").read_text())["file"]
    for a in an.itertuples():
        ls = lines.get(a.unit_id, [])
        if ls:
            add(a.anomaly_id, "log_lines", f"{file_name}:lines={','.join(str(x) for x in ls)}",
                f"{len(ls)} raw lines from {file_name} (new event types and errors first), lines {ls[0]}..{ls[-1]}")

    # ---- SHAP + counterfactual for the top anomalies ----
    in_test = an["unit_id"].map(units["split"]) == "test"     # top half overall + top half of the held-out test split
    top = an[an.index.isin(an.head(TOP_EXPLAIN // 2).index) | an.index.isin(an[in_test].head(TOP_EXPLAIN // 2).index)]
    shap_rows, cf_rows = [], []
    X_top = counts.loc[top["unit_id"]]
    shap_models = [m for m in ["D5", "SUP"] if m in models]
    shap_tables = {m: shap_explain.shap_values(m, models[m], X_top) for m in shap_models}
    med = base_t["train_median"].reindex(counts.columns).fillna(0)
    for a in top.itertuples():
        c = counts.loc[a.unit_id]
        for m, tab in shap_tables.items():
            tk = shap_explain.top_k(tab.loc[a.unit_id], c, k=5)
            for t, v, cnt in tk:
                shap_rows.append({"anomaly_id": a.anomaly_id, "model": m, "template_id": t, "value": round(v, 4),
                                  "count": cnt})
            if tk:
                add(a.anomaly_id, "shap", f"shap.parquet:anomaly_id={a.anomaly_id}:model={m}",
                    f"{m} top drivers: " + ", ".join(f"{t} '{templates.at[t, 'name']}' ({v:+.3f})" for t, v, _ in tk[:3]))
        cf = explain_counterfactual(a, c, models, thresholds, shap_tables, med, units)
        if cf:
            cf_rows.append({"anomaly_id": a.anomaly_id, **cf, "steps": json.dumps(cf["steps"])})
            change = ", ".join(f"{s['template_id']} {fmt(s['from_count'])}->{fmt(s['to_count'])}" for s in cf["steps"])
            add(a.anomaly_id, "counterfactual", f"counterfactual.parquet:anomaly_id={a.anomaly_id}",
                f"{cf['detector']} score {cf['score_before']:.3f} -> {cf['score_after']:.3f} "
                f"(threshold {cf['threshold']:.3f}) if {change or 'no change'}"
                + ("" if cf["reached_normal"] else " (still above threshold after 5 steps)"))

    an["evidence_ids"] = an["anomaly_id"].map(ev_ids)
    an.to_parquet(out / "anomalies.parquet", index=False)
    pd.DataFrame(ev_rows).drop_duplicates("evidence_id").to_parquet(out / "evidence.parquet", index=False)
    pd.DataFrame(shap_rows, columns=["anomaly_id", "model", "template_id", "value", "count"]).to_parquet(
        out / "shap.parquet", index=False)
    pd.DataFrame(cf_rows).to_parquet(out / "counterfactual.parquet", index=False)
    write_manifest(dataset, thresholds, models)
    print(f"[{dataset}] detection done in {time.time() - t0:.0f}s; thresholds: "
          + ", ".join(f"{k}={v['threshold']:.3f}" for k, v in thresholds.items()))
    return an


def explain_counterfactual(a, c, models, thresholds, shap_tables, med, units) -> dict | None:
    """Pick the strongest fired detector we can explain and search for the smallest fix."""
    from logpulse.detect import d2_count_distance, d5_iforest, supervised
    dets = a.detectors
    if "D5" in dets and "D5" in shap_tables:
        order = shap_tables["D5"].loc[a.unit_id].sort_values(ascending=False).index.tolist()
        fn = lambda x: float(d5_iforest.score(models["D5"], x.to_frame().T, {}).iloc[0])
        return {"detector": "D5", **counterfactual.greedy(c, order, fn, thresholds["D5"]["threshold"], med)}
    if "SUP" in dets and "SUP" in shap_tables:
        order = shap_tables["SUP"].loc[a.unit_id].sort_values(ascending=False).index.tolist()
        fn = lambda x: float(supervised.score(models["SUP"], x.to_frame().T, {}).iloc[0])
        return {"detector": "SUP", **counterfactual.greedy(c, order, fn, thresholds["SUP"]["threshold"], med)}
    if "D2" in dets:
        m = models["D2"]
        zv = np.log1p(c.reindex(m["cols"], fill_value=0).to_numpy(dtype=float))[None, :]
        resid = pd.Series(((zv - m["pca"].inverse_transform(m["pca"].transform(zv))) ** 2)[0], index=m["cols"])
        order = resid.sort_values(ascending=False).index.tolist()
        fn = lambda x: float(d2_count_distance.score(m, x.to_frame().T, {}).iloc[0])
        return {"detector": "D2", **counterfactual.greedy(c, order, fn, thresholds["D2"]["threshold"], med)}
    if "D1" in dets:
        order = [t for t in c.index if t.startswith("N") and c[t] > 0]
        fn = lambda x: float(sum(x[t] for t in x.index if t.startswith("N")))
        return {"detector": "D1", **counterfactual.greedy(c, order, fn, 1.0, med, max_steps=10)}
    return None


def collect_lines(dataset: str, an: pd.DataFrame, focus: dict) -> dict:
    """Up to LINES_PER_ANOMALY line numbers per anomalous unit: new event types first, then the unit's top
    event types, then errors. One DuckDB query for all anomalies."""
    if an.empty:
        return {}
    con = connect()
    _events_view(con, dataset)
    a = pd.DataFrame({"unit_id": an["unit_id"], "start": an["start"], "end": an["end"],
                      "focus": an["unit_id"].map(lambda u: ",".join(focus.get(u, [])))})
    con.register("a", a)
    if dataset in SESSION_DATASETS:
        src = """SELECT x.*, a.focus FROM (SELECT unnest(string_split(session_id, ',')) AS unit_id, line_no,
                 template_id, is_error, is_new FROM ev WHERE session_id IS NOT NULL) x JOIN a USING (unit_id)"""
    else:
        src = """SELECT a.unit_id, e.line_no, e.template_id, e.is_error, e.is_new, a.focus
                 FROM ev e JOIN a ON e.ts >= a.start AND e.ts < a."end" """
    df = con.execute(f"""SELECT unit_id, line_no FROM (
            SELECT unit_id, line_no, row_number() OVER (PARTITION BY unit_id ORDER BY
                is_new::INT * 4 + list_contains(string_split(focus, ','), template_id)::INT * 2 + is_error DESC,
                line_no) AS rn
            FROM ({src})) WHERE rn <= {LINES_PER_ANOMALY} ORDER BY unit_id, line_no""").df()
    con.close()
    return df.groupby("unit_id")["line_no"].apply(list).to_dict()


def write_manifest(dataset: str, thresholds: dict, models: dict) -> None:
    from logpulse.eval.rerun_diff import table_hash
    art, out = artifacts(dataset), processed(dataset)
    man = {"dataset": dataset, "seed": SEED, "detectors": list(models), "thresholds": thresholds,
           "hashes": {t: table_hash(out / f"{t}.parquet") for t in
                      ["events", "templates", "units", "counts", "anomalies", "evidence", "shap", "counterfactual"]}}
    prev = art / "manifest.json"
    if prev.exists():
        (art / "manifest.prev.json").write_text(prev.read_text())
    prev.write_text(json.dumps(man, indent=2, default=str))
