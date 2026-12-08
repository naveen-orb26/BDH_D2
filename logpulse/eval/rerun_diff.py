"""Repeatability check: hash every output table; a rerun must give the same hashes (diff = 0).

    python -m logpulse.eval.rerun_diff --dataset openssh
"""
import argparse
import hashlib
import json

import pandas as pd

from logpulse.common.config import DATASETS, artifacts, processed

D2_TABLES = ["grid", "incidents", "causal_edges", "hawkes_edges", "risk", "precursors", "risk_major",
             "precursors_major", "block_risk", "graph_nodes", "graph_edges", "incident_links", "rootcause", "evidence_d2"]


def table_hash(path) -> str | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    for c in df.columns:                     # lists/dicts -> text so they can be hashed
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: json.dumps(v.tolist() if hasattr(v, "tolist") else v, default=str))
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha1(h.tobytes() + ",".join(df.columns).encode()).hexdigest()[:16]


def write_d2_manifest(dataset: str) -> None:
    """Day 2 (correlate): hash every Day 2 table; keep the previous manifest for the diff."""
    art = artifacts(dataset)
    path, prev = art / "manifest_d2.json", art / "manifest_d2.prev.json"
    if path.exists():
        prev.write_text(path.read_text())
    hashes = {t: table_hash(processed(dataset) / f"{t}.parquet") for t in D2_TABLES}
    path.write_text(json.dumps({"hashes": hashes}, indent=2))


def diff_d2(dataset: str) -> dict:
    art = artifacts(dataset)
    if not (art / "manifest_d2.prev.json").exists():
        print(f"[{dataset}] Day 2: no previous run to compare with: run `correlate` again")
        return {}
    cur = json.loads((art / "manifest_d2.json").read_text())["hashes"]
    prev = json.loads((art / "manifest_d2.prev.json").read_text())["hashes"]
    changed = [k for k in cur if cur[k] != prev.get(k)]
    print(f"[{dataset}] Day 2 rerun diff: {len(changed)} tables changed" + (f" -> {changed}" if changed else " (identical)"))
    return {"d2_tables_changed": changed}


def diff(dataset: str) -> dict:
    art = artifacts(dataset)
    cur = json.loads((art / "manifest.json").read_text())
    prev_p = art / "manifest.prev.json"
    if not prev_p.exists():
        print(f"[{dataset}] no previous run to compare with: run `detect` again")
        return {}
    prev = json.loads(prev_p.read_text())
    changed = {k: (prev["hashes"].get(k), v) for k, v in cur["hashes"].items() if prev["hashes"].get(k) != v}
    thr_changed = prev["thresholds"] != cur["thresholds"]
    print(f"[{dataset}] rerun diff: {len(changed)} tables changed{', thresholds changed' if thr_changed else ''}"
          + (f" -> {list(changed)}" if changed else " (identical)"))
    return {"tables_changed": list(changed), "thresholds_changed": thr_changed}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all")
    a = p.parse_args()
    for ds in DATASETS if a.dataset == "all" else [a.dataset]:
        diff(ds)
        diff_d2(ds)
