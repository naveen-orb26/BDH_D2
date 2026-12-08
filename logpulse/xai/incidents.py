"""C1 Incidents: merge anomalies that belong to the same failure into one incident (design v2 §4.1).

Why: one failure fires many windows (or, on HDFS, thousands of sessions). Agents and people reason about
incidents, not about individual flags. Only High/Medium anomalies are used.

Two kinds, because the data behaves differently (measured 8 Dec):
  * burst (window datasets): walk the steps of the shared time grid that have a High/Medium flag. A step joins the
    current incident if the gap is <= max(2 steps, 30 min) AND its focus event types (the 4 most common types
    named in its anomalies' evidence) overlap the incident's last step (Jaccard >= 0.2); else a new incident starts.
  * failure_mode (HDFS sessions): HDFS failures do not come in bursts - in every minute 2-3% of sessions are
    anomalous in train, val and test alike. So an incident is a group of flagged sessions with the same signature
    (their 2 top focus event types), cut where the gap exceeds 30 min, with at least MIN_SESSIONS sessions.
"""
from collections import Counter

import pandas as pd

from logpulse.common.config import processed
from logpulse.common.ids import stable_hash
from logpulse.ingest.store import read_table
from logpulse.xai.timeline import anomaly_focus

MAX_GAP_MIN = 30
MIN_JACCARD = 0.2
FOCUS_K = 4
MIN_SESSIONS = 20
SEV_RANK = {"High": 0, "Medium": 1, "Low": 2}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def _bursts(an: pd.DataFrame, max_gap: int) -> list[pd.DataFrame]:
    groups, cur, last_step, last_types = [], None, None, set()
    for s, d in an.groupby("step"):
        types = {t for t, _ in Counter(t for f in d["focus"] for t in f).most_common(FOCUS_K)}
        if cur is not None and s - last_step <= max_gap + 1 and jaccard(types, last_types) >= MIN_JACCARD:
            cur.append(d)
        else:
            cur = [d]
            groups.append(cur)
        last_step, last_types = s, types
    return [pd.concat(g) for g in groups]


def _failure_modes(an: pd.DataFrame, max_gap: int) -> list[pd.DataFrame]:
    an = an.assign(signature=[",".join(sorted(f[:2])) for f in an["focus"]])
    groups = []
    for _, d in an.sort_values("step").groupby("signature"):
        run_id = (d["step"].diff().fillna(0) > max_gap + 1).cumsum()
        groups += [r for _, r in d.groupby(run_id) if len(r) >= MIN_SESSIONS]
    return groups


def build_incidents(dataset: str) -> pd.DataFrame:
    grid = read_table(dataset, "grid", columns=["step", "start", "split"])
    g = int((grid["start"].iloc[1] - grid["start"].iloc[0]).total_seconds())
    an = anomaly_focus(dataset)
    an = an[an["severity"] != "Low"].copy()
    an["step"] = ((pd.to_datetime(an["start"]).dt.floor(f"{g}s") - grid["start"].iloc[0]).dt.total_seconds() // g).astype(int)
    max_gap = max(2, (MAX_GAP_MIN * 60) // g)
    session = read_table(dataset, "units", columns=["unit_type"])["unit_type"].iloc[0] == "session"
    kind = "failure_mode" if session else "burst"
    groups = (_failure_modes if session else _bursts)(an, max_gap)

    rows = []
    for d in groups:
        d = d.assign(_r=d["severity"].map(SEV_RANK)).sort_values(["_r", "score", "anomaly_id"], ascending=[True, False, True])
        s0, s1 = int(d["step"].min()), int(d["step"].max())
        start, end = grid.at[s0, "start"], grid.at[s1, "start"] + pd.Timedelta(seconds=g)
        types = Counter(t for f in d["focus"] for t in f)
        top = d.head(5)
        rows.append({
            "incident_id": "I-" + stable_hash(dataset, kind, start, end, ",".join(sorted(types)), n=10),
            "kind": kind, "start": start, "end": end, "first_step": s0, "last_step": s1,
            "n_steps": int(d["step"].nunique()), "n_anomalies": len(d), "n_high": int((d["severity"] == "High").sum()),
            "max_severity": d["severity"].iloc[0],
            "top_event_types": [t for t, _ in sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))[:6]],
            "anomaly_ids": list(top["anomaly_id"]),
            "evidence_ids": [e for ids in top["evidence_ids"] for e in list(ids)[:2]][:10],
            "split": grid.at[s0, "split"],
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["start", "incident_id"]).reset_index(drop=True)
        out["duration_min"] = ((out["end"] - out["start"]).dt.total_seconds() / 60).round(1)
    out.to_parquet(processed(dataset) / "incidents.parquet", index=False)
    per = out["split"].value_counts().reindex(["train", "val", "test"], fill_value=0).to_dict() if len(out) else {}
    print(f"[{dataset}] incidents ({kind}): {len(out)} from {len(an):,} High/Medium anomalies "
          f"(merge gap {max_gap} steps of {g} s); per split {per}")
    return out
