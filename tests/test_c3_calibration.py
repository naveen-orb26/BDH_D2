"""Tests for Task C3: thin-split threshold calibration options (fixtures for Windows, real for HealthApp)."""
import numpy as np
import pandas as pd
import pytest

from logpulse.common.config import UNLABELLED_CALIBRATION, UNLABELLED_PERCENTILE, processed
from logpulse.detect.run import pick_threshold
from logpulse.eval.calibration import compare_calibrations, evaluate_calibration_frames


def _make_thin_val_windows_fixture(seed: int = 42):
    """Fixture mimicking Windows ~2M-line slice: 508 train, 61 val (thin!), 253 test units."""
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te = 508, 61, 253
    n = n_tr + n_va + n_te
    starts = pd.date_range("2016-09-28 04:30:30", periods=n, freq="5s")
    ends = starts + pd.Timedelta(seconds=5)
    splits = ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te

    e1 = rng.poisson(12, size=n)
    e2 = rng.poisson(2, size=n)
    # Plant one heavy outlier in the thin 61-unit val split so val p99 jumps high
    e2[n_tr + 5] += 150

    units = pd.DataFrame(
        {
            "unit_id": [f"W{i:04d}" for i in range(n)],
            "unit_type": "window",
            "start": starts,
            "end": ends,
            "n_lines": e1 + e2,
            "n_error": e2,
            "n_warn": 0,
            "n_new_templates": 0,
            "label": pd.array([pd.NA] * n, dtype="Int8"),
            "split": splits,
        }
    )
    counts = pd.DataFrame({"unit_id": units["unit_id"], "E1": e1, "E2": e2}).set_index("unit_id")
    templates = pd.DataFrame(
        {
            "template_id": ["E1", "E2"],
            "text": ["info msg", "error failed msg"],
            "count": [int(e1.sum()), int(e2.sum())],
            "category": ["info", "error"],
        }
    )
    p95_err = float(units.loc[units["split"] == "train", "n_error"].quantile(0.95))
    return units, counts, templates, p95_err


def test_defaults_unchanged_and_labelled_untouched():
    assert UNLABELLED_CALIBRATION == "val"
    assert UNLABELLED_PERCENTILE == 0.99

    s_val = pd.Series([0.1, 0.2, 0.8, 0.9])
    y_val = pd.Series([0, 0, 1, 1])
    thr_default, how_default = pick_threshold("D5", s_val, y_val)
    thr_alt, how_alt = pick_threshold("D5", s_val, y_val, s_calib=pd.Series([0.5, 0.6]), calibration="train", percentile=0.95)
    assert thr_default == thr_alt
    assert how_default == how_alt == "best F1 on validation labels"


def test_windows_thin_val_fixture_comparison():
    units, counts, templates, p95_err = _make_thin_val_windows_fixture()
    rows = evaluate_calibration_frames(
        units, counts, templates, p95_err,
        calibrations=("val", "train", "cv_train_val"),
        percentiles=(0.99, 0.95),
    )
    assert len(rows) == 6
    by_key = {(r["calibration"], r["percentile"]): r for r in rows}
    # Outlier in thin 61-unit val raises val@0.99 D3 threshold above cv_train_val@0.99
    assert by_key[("val", 0.99)]["thresholds"]["D3"] > by_key[("cv_train_val", 0.99)]["thresholds"]["D3"]
    for r in rows:
        assert "clean_flag_rate" in r
        assert "test_flagged_fraction" in r
        assert len(r["error_burst_by_size"]) == 3


def test_windows_skips_when_missing():
    if (processed("windows") / "units.parquet").exists():
        pytest.skip("Windows present locally")
    res = compare_calibrations("windows")
    assert res["skipped"] is True
    assert "TBD" in res["reason"]


def test_healthapp_calibration_real_or_skip():
    if not (processed("healthapp") / "units.parquet").exists():
        pytest.skip("HealthApp processed data not present locally")
    res = compare_calibrations("healthapp")
    assert res["val_units"] == 259
    assert len(res["results"]) == 6
