"""Read side of the data: DuckDB over the Parquet files, and raw-line lookup for evidence.

Only the pipeline writes Parquet. Agents and the UI use `query()` / `get_raw_lines()` (read-only).
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from logpulse.common.config import processed, raw

INDEX_EVERY = 10_000


def table_path(dataset: str, name: str, sample: bool = False) -> Path:
    base = processed(dataset) / ("sample" if sample else "")
    return base / f"{name}.parquet"


def connect() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB; Parquet files are only read through it."""
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 4")
    return con


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    with connect() as con:
        return con.execute(sql, params or []).df()


def read_table(dataset: str, name: str, columns: list[str] | None = None, sample: bool = False) -> pd.DataFrame:
    return pd.read_parquet(table_path(dataset, name, sample), columns=columns)


def get_raw_lines(dataset: str, file: str, line_nos: list[int]) -> dict[int, str]:
    """Return {line_no: raw text} using the byte-offset index (one seek per 10k-line block)."""
    path = raw(dataset) / file
    idx_path = path.with_suffix(".lineidx.npy")
    idx = np.load(idx_path) if idx_path.exists() else np.array([0])
    wanted = sorted(set(int(n) for n in line_nos))
    out = {}
    with open(path, "rb") as f:
        for n in wanted:
            block = min((n - 1) // INDEX_EVERY, len(idx) - 1)
            f.seek(int(idx[block]))
            cur = block * INDEX_EVERY + 1
            for line in f:
                if cur == n:
                    out[n] = line.decode("utf-8", "replace").rstrip("\r\n")
                    break
                cur += 1
    return out
