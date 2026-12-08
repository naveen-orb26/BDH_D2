"""Tests for strict burst-onset early-warning evaluation (Task C1, using fixtures including BGL)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from logpulse.eval.early_warning import (
    EarlyWarningConfig,
    evaluate_early_warning_frames,
    extract_flag_sources,
    minutes_to_windows,
)


def _make_bgl_fixture(n: int = 80, burst_starts=(20, 45, 65), burst_len: int = 3, lead: int = 2):
    """Synthetic BGL-like 300 s window fixture with planted early signals before bursts."""
    starts = pd.date_range("2005-06-03 00:00:00", periods=n, freq="300s")
    ends = starts + pd.Timedelta(seconds=300)
    units = pd.DataFrame(
        {
            "unit_id": [f"W{i:03d}" for i in range(n)],
            "start": starts,
            "end": ends,
        }
    ).set_index("unit_id", drop=False)

    target = pd.Series(False, index=units.index)
    d5 = pd.Series(False, index=units.index)
    v2 = pd.Series(False, index=units.index)
    va = pd.Series(False, index=units.index)

    for b in burst_starts:
        for k in range(b, min(n, b + burst_len)):
            target.iloc[k] = True
            # Inside-burst flags must be excluded by the evaluator.
            d5.iloc[k] = True
            va.iloc[k] = True
        if b - lead >= 0:
            d5.iloc[b - lead] = True
            va.iloc[b - lead] = True
            v2.iloc[b - lead] = True

    scores = pd.DataFrame(
        {
            "fired_D1": False,
            "fired_D2": v2,
            "fired_D3": False,
            "fired_D5": d5,
            "fired_SUP": False,
        },
        index=units.index,
    )
    return units, scores, target


def test_minutes_to_windows_warns_on_fractional():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        w_exact = minutes_to_windows(60, 600)
        assert w_exact == 6
        assert len(rec) == 0

    with pytest.warns(UserWarning, match="not a whole number"):
        w_frac = minutes_to_windows(15, 600)
        assert w_frac == 2


def test_bgl_fixture_burst_onset_and_inside_burst_excluded():
    units, scores, target = _make_bgl_fixture(n=80, burst_starts=(20, 45, 65), burst_len=3, lead=2)
    flags = extract_flag_sources(scores)
    res = evaluate_early_warning_frames(
        units=units,
        flags=flags,
        target=target,
        window_s=300,
        target_label="REAL (fixture)",
        config=EarlyWarningConfig(horizon_windows=4, bootstrap_iters=200, seed=42),
    )
    assert res["n_bursts"] == 3
    assert res["n_burst_windows"] == 9
    assert res["low_confidence"] is True
    for src in ["D5", "vote_2plus", "vote_any"]:
        m = res["sources"][src]
        assert m["early_flag_rate"] == 1.0
        assert m["chance_rate"] < 0.25
        assert m["persistence_rate"] == 0.0
        assert m["beats_persistence"] is True
        assert m["median_lead_windows"] == 2.0
        assert m["median_lead_minutes"] == 10.0


def test_leakage_check_shift_collapses_metric_and_future_ts_fails():
    units, scores, target = _make_bgl_fixture(n=120, burst_starts=(20, 40, 60, 80, 100), burst_len=3, lead=3)
    flags = extract_flag_sources(scores)

    # Unshifted has clear signal (5/5 bursts hit at lead 3, 0 at lag 1)
    good = evaluate_early_warning_frames(
        units=units,
        flags=flags,
        target=target,
        window_s=300,
        target_label="REAL (fixture)",
        config=EarlyWarningConfig(horizon_windows=4, bootstrap_iters=200, seed=42),
    )
    assert good["sources"]["D5"]["rate_minus_chance"] > 0.7

    # Shifting target far out of alignment collapses the early-warning metric
    shifted_target = pd.Series(np.roll(target.to_numpy(), 10), index=target.index)
    collapsed = evaluate_early_warning_frames(
        units=units,
        flags=flags,
        target=shifted_target,
        window_s=300,
        target_label="REAL (fixture)",
        config=EarlyWarningConfig(horizon_windows=4, bootstrap_iters=200, seed=42),
    )
    assert collapsed["sources"]["D5"]["early_flag_rate"] == 0.0
    assert collapsed["sources"]["D5"]["rate_minus_chance"] <= 0.0

    # Future feature timestamp must fail loudly
    bad_fmax = units["end"].copy()
    bad_fmax.iloc[5] = bad_fmax.iloc[5] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Future leakage detected"):
        evaluate_early_warning_frames(
            units=units,
            flags=flags,
            target=target,
            window_s=300,
            target_label="REAL (fixture)",
            feature_max_ts=bad_fmax,
        )


@pytest.mark.parametrize("dataset,expected_label", [
    ("openssh", "PSEUDO"),
    ("healthapp", "PROXY"),
    ("proxifier", "PROXY"),
])
def test_early_warning_local_datasets_or_skip(dataset, expected_label):
    from logpulse.common.config import processed
    from logpulse.eval.early_warning import evaluate_early_warning

    if not (processed(dataset) / "units.parquet").exists():
        pytest.skip(f"{dataset} processed data not present locally")
    res = evaluate_early_warning(dataset)
    assert res["applicable"] is True
    assert res["target_label"] == expected_label
    assert set(res["sources"].keys()) == {"D5", "vote_2plus", "vote_any"}

