"""Chronological split per dataset: train 60% / val 20% / test 20% of lines by time.
The cut times are fixed once by the parser (artifacts/<dataset>/split.json); units take the split of their start."""
import json

import pandas as pd

from logpulse.common.config import artifacts, processed


def cuts(dataset: str) -> dict:
    return json.loads((artifacts(dataset) / "split.json").read_text())


def split_table(dataset: str) -> pd.DataFrame:
    """Units, lines and anomaly ratio per split (printed by `chunk`, shown in the UI)."""
    u = pd.read_parquet(processed(dataset) / "units.parquet")
    t = u.groupby("split").agg(units=("unit_id", "size"), lines=("n_lines", "sum"), anomalous=("label", "sum"))
    t["anomaly_ratio"] = t["anomalous"] / t["units"]
    return t.reindex(["train", "val", "test"])
