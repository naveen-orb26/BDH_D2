"""Fixture tests for Task C4 experimental HDFS session-prefix scoring prototype."""
import numpy as np
import pandas as pd
import pytest

from logpulse.common.config import processed
from logpulse.eval.session_prefix import evaluate_hdfs_prefix, evaluate_session_prefix_frames


def _make_hdfs_prefix_fixture(n_sessions: int = 80, events_per_session: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    ev_rows = []
    u_rows = []
    t0 = pd.Timestamp("2008-11-09 20:00:00")
    line_no = 1
    for s_idx in range(n_sessions):
        sid = f"blk_{1000 + s_idx}"
        is_anom = int(s_idx % 4 == 0)
        split = "train" if s_idx < 48 else ("val" if s_idx < 64 else "test")
        s_start = t0 + pd.Timedelta(seconds=s_idx * 30)
        for e_idx in range(events_per_session):
            ts = s_start + pd.Timedelta(seconds=e_idx * 2)
            # Anomalous sessions emit E99 early (at event index 1 and 2)
            if is_anom and e_idx in (1, 2, 3):
                tid = "E99"
            else:
                tid = f"E{1 + int(rng.integers(0, 3))}"
            ev_rows.append({"line_no": line_no, "ts": ts, "template_id": tid, "session_id": sid, "label": is_anom})
            line_no += 1
        u_rows.append({
            "unit_id": sid,
            "unit_type": "session",
            "start": s_start,
            "end": s_start + pd.Timedelta(seconds=(events_per_session - 1) * 2),
            "n_lines": events_per_session,
            "n_error": 3 if is_anom else 0,
            "n_warn": 0,
            "n_new_templates": 0,
            "label": is_anom,
            "split": split,
        })
    return pd.DataFrame(ev_rows), pd.DataFrame(u_rows)


@pytest.mark.parametrize("detector", ["SUP", "D2"])
def test_session_prefix_prototype_fixture(detector):
    events, units = _make_hdfs_prefix_fixture()
    res = evaluate_session_prefix_frames(events, units, detector_name=detector, k_values=(3, 5, 10))
    assert res["experimental"] is True
    assert set(res["by_k"].keys()) == {"3", "5", "10"}
    assert res["by_k"]["5"]["pr_auc"] > 0.5
    if detector == "SUP":
        assert res["by_k"]["5"]["f1"] >= 0.8
        assert res["median_events_before_end"] > 0
        assert res["median_seconds_before_end"] > 0


def test_hdfs_prefix_skips_when_missing():
    if (processed("hdfs") / "events.parquet").exists():
        pytest.skip("HDFS present locally")
    res = evaluate_hdfs_prefix("hdfs")
    assert res["skipped"] is True
    assert "TBD" in res["reason"]
