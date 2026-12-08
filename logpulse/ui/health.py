"""Health score (0-100) per system and per service (component), test period. Read-only (DuckDB on Parquet).

A ranking aid we defined – not a measured probability. Start at 100 and subtract:
  - up to 40 for PROBLEM LINES above normal: problem-line rate in test minus the same component's rate in train
    (problem line = level WARN/ERROR/FATAL/SEVERE/FAILURE, or an event type our rules put in error/warning/timeout);
    full 40 at +25 percentage points
  - up to 40 for lines inside High/Medium anomalies: share of the component's test lines inside them, x 40
  - up to 20 for NEW event types (seen only after the parser froze): full 20 at 5% of lines
Level: >= 80 Healthy, 50-80 Watch, < 50 Unhealthy."""
import json

import duckdb
import pandas as pd
import streamlit as st

from logpulse.common.config import processed

PROBLEM_LEVELS = "('WARN','WARNING','ERROR','FATAL','SEVERE','FAILURE','CRITICAL')"
PROBLEM_CATS = "('error','warning','timeout')"
MIN_LINES = 50          # services with fewer test lines are shown but marked "few lines"


def level(score: float) -> str:
    return "Healthy" if score >= 80 else ("Watch" if score >= 50 else "Unhealthy")


@st.cache_data(show_spinner="Computing health scores…")
def service_health(ds: str) -> pd.DataFrame:
    d = processed(ds)
    ev, tp, an = [(d / f).as_posix() for f in ["events.parquet", "templates.parquet", "anomalies.parquet"]]
    sp = json.loads((d / "profile.json").read_text())["split"]
    session = ds == "hdfs"                     # HDFS units are blocks: an event is inside an anomaly via its block
    inside = (f"e.session_id IN (SELECT unit_id FROM '{an}' WHERE severity IN ('High','Medium'))" if session else
              f"EXISTS (SELECT 1 FROM '{an}' a WHERE a.severity IN ('High','Medium') AND e.ts BETWEEN a.start AND a.\"end\")")
    q = f"""
    WITH e AS (
      SELECT e.component, e.ts, e.session_id, e.template_id,
             (coalesce(e.level, '') IN {PROBLEM_LEVELS} OR coalesce(t.category, '') IN {PROBLEM_CATS}) AS problem,
             CASE WHEN e.ts < TIMESTAMP '{sp['train_end']}' THEN 'train'
                  WHEN e.ts >= TIMESTAMP '{sp['val_end']}' THEN 'test' ELSE 'val' END AS split
      FROM '{ev}' e LEFT JOIN '{tp}' t USING (template_id))
    SELECT coalesce(component, '(none)') AS component,
           count(*) FILTER (WHERE split = 'test') AS test_lines,
           avg(problem::INT) FILTER (WHERE split = 'train') AS problem_rate_train,
           avg(problem::INT) FILTER (WHERE split = 'test') AS problem_rate_test,
           avg((template_id LIKE 'N%')::INT) FILTER (WHERE split = 'test') AS new_type_share,
           avg(({inside})::INT) FILTER (WHERE split = 'test') AS in_anomaly_share
    FROM e GROUP BY 1"""
    df = duckdb.sql(q).df()
    df = df[df["test_lines"] > 0].fillna({"problem_rate_train": 0.0, "new_type_share": 0.0, "in_anomaly_share": 0.0})
    df["problem_rate_test"] = df["problem_rate_test"].fillna(0.0)
    excess = (df["problem_rate_test"] - df["problem_rate_train"]).clip(lower=0)
    df["minus_problems"] = (40 * (excess / 0.25).clip(upper=1)).round(1)
    df["minus_anomalies"] = (40 * df["in_anomaly_share"]).round(1)
    df["minus_new_types"] = (20 * (df["new_type_share"] / 0.05).clip(upper=1)).round(1)
    df["health"] = (100 - df["minus_problems"] - df["minus_anomalies"] - df["minus_new_types"]).clip(lower=0).round(0)
    df["level"] = df["health"].map(level)
    df["note"] = (df["test_lines"] < MIN_LINES).map({True: f"few lines (< {MIN_LINES})", False: ""})
    for c in ["problem_rate_train", "problem_rate_test", "new_type_share", "in_anomaly_share"]:
        df[c] = df[c].round(4)
    return df.sort_values(["health", "test_lines"], ascending=[True, False]).reset_index(drop=True)


def system_health(ds: str) -> dict:
    """System score = the services' scores weighted by their test lines (big services count more)."""
    df = service_health(ds)
    w = df["test_lines"] / df["test_lines"].sum()
    score = float(round((df["health"] * w).sum()))
    big = df[df["test_lines"] >= MIN_LINES]          # a service with a handful of lines is too noisy to call "worst"
    worst = (big if len(big) else df).iloc[0]
    return {"health": score, "level": level(score), "services": len(df),
            "unhealthy": int((df["level"] == "Unhealthy").sum()), "watch": int((df["level"] == "Watch").sum()),
            "worst": worst["component"], "worst_health": float(worst["health"])}
