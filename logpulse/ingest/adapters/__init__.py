"""One adapter per dataset. An adapter turns a list of raw lines into a DataFrame with:
line_no, ts, component, level, message, session_id, label   (unparsed lines have ts = NaT)

Each adapter module defines: RAW_FILE, SAMPLE_FILE, PATTERN, DRAIN (sim_th, depth), to_frame(lines, first_line_no, state).
"""
import importlib

import pandas as pd

FRAME_COLUMNS = ["line_no", "ts", "component", "level", "message", "session_id", "label"]


def get_adapter(dataset: str):
    return importlib.import_module(f"logpulse.ingest.adapters.{dataset}")


def regex_frame(lines: list[str], pattern: str, first_line_no: int) -> pd.DataFrame:
    """Split each line into named regex groups. Lines that do not match get NaN fields."""
    s = pd.Series(lines, dtype="object")
    df = s.str.extract(pattern)
    df.insert(0, "line_no", range(first_line_no, first_line_no + len(lines)))
    return df


def finish(df: pd.DataFrame, ts, component, level, message, session_id=None, label=None) -> pd.DataFrame:
    """Assemble the common adapter output columns."""
    n = len(df)
    out = pd.DataFrame({
        "line_no": df["line_no"].astype("int64"),
        "ts": pd.to_datetime(ts, errors="coerce"),
        "component": component if component is not None else pd.Series([None] * n, dtype="object"),
        "level": level if level is not None else pd.Series([None] * n, dtype="object"),
        "message": message,
        "session_id": session_id if session_id is not None else pd.Series([None] * n, dtype="object"),
        "label": label if label is not None else pd.Series([pd.NA] * n, dtype="Int8"),
    })
    out["label"] = out["label"].astype("Int8")
    return out[FRAME_COLUMNS]


def roll_years(month: pd.Series, state: dict, base_year: int) -> pd.Series:
    """Logs without a year: start at base_year and add 1 each time the month jumps back (Dec -> Jan)."""
    year = state.setdefault("year", base_year)
    last = state.get("last_month")
    years = []
    for m in month:
        if pd.isna(m):
            years.append(year)
            continue
        m = int(m)
        if last is not None and m < last - 6:
            year += 1
        last = m
        years.append(year)
    state["year"], state["last_month"] = year, last
    return pd.Series(years, index=month.index)
