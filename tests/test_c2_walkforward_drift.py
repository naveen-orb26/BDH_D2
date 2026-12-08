"""Tests for Task C2: walk-forward evaluation, drift diagnostic, and periodic Drain3 re-learning (fixtures only for BGL)."""
import numpy as np
import pandas as pd
import pytest

from logpulse.common.config import DRAIN_PERIODIC_RELEARN, processed
from logpulse.eval.drift import compute_drift, distribution_distances, simulate_periodic_relearn
from logpulse.eval.walkforward import evaluate_walkforward, evaluate_walkforward_frames, iter_walkforward_slices


def _make_bgl_drift_fixture(n_units: int = 300, seed: int = 42):
    """Synthetic BGL-like 300s unit table where failure template shifts mid-timeline."""
    rng = np.random.default_rng(seed)
    starts = pd.date_range("2005-06-03 00:00:00", periods=n_units, freq="300s")
    ends = starts + pd.Timedelta(seconds=300)

    # First half: failures correlate with E2; second half (including test): failures shift to E3.
    e1 = rng.poisson(20, size=n_units)
    e2 = rng.poisson(2, size=n_units)
    e3 = rng.poisson(2, size=n_units)
    labels = np.zeros(n_units, dtype=int)

    for i in range(n_units):
        if i % 11 == 0:
            labels[i] = 1
            if i < 150:
                e2[i] += 25
            else:
                e3[i] += 25

    splits = ["train" if i < int(0.6 * n_units) else ("val" if i < int(0.8 * n_units) else "test")
              for i in range(n_units)]
    units = pd.DataFrame(
        {
            "unit_id": [f"W{i:04d}" for i in range(n_units)],
            "unit_type": "window",
            "start": starts,
            "end": ends,
            "n_lines": e1 + e2 + e3,
            "n_error": e2 + e3,
            "n_warn": 0,
            "n_new_templates": 0,
            "label": labels,
            "split": splits,
        }
    )
    counts = pd.DataFrame({"unit_id": units["unit_id"], "E1": e1, "E2": e2, "E3": e3}).set_index("unit_id")
    return units, counts


def test_iter_walkforward_slices_chronological():
    slices = list(iter_walkforward_slices(n_units=300, lookback_units=100, val_units=30, test_units=20,
                                        step_units=20, first_test_idx=240))
    assert len(slices) == 3
    for s in slices:
        assert s.train_slice.stop == s.val_slice.start
        assert s.val_slice.stop == s.test_slice.start
        assert (s.train_slice.stop - s.train_slice.start) == 100
        assert (s.val_slice.stop - s.val_slice.start) == 30
    assert slices[0].test_slice == slice(240, 260)
    assert slices[-1].test_slice == slice(280, 300)


def test_walkforward_bgl_fixture_adapts_to_drift():
    units, counts = _make_bgl_drift_fixture(n_units=300)
    res = evaluate_walkforward_frames(
        units,
        counts,
        detectors=("D5", "SUP"),
        lookback_units=80,
        val_units=30,
        step_units=20,
    )
    assert res["n_folds"] == 3
    assert set(res["detectors"].keys()) == {"D5", "SUP"}
    sup = res["detectors"]["SUP"]
    assert len(sup["per_fold"]) == 3
    assert sup["pooled_walkforward"] is not None
    assert sup["single_split_same_region"] is not None
    assert "pr_auc" in sup["pooled_walkforward"]
    assert sup["pooled_walkforward"]["f1"] >= sup["single_split_same_region"]["f1"]


def test_walkforward_skips_when_bgl_missing():
    if (processed("bgl") / "units.parquet").exists():
        pytest.skip("BGL present locally")
    res = evaluate_walkforward("bgl")
    assert res["skipped"] is True
    assert "TBD" in res["reason"]


def test_drift_distances_and_periodic_relearn_flag():
    assert DRAIN_PERIODIC_RELEARN is False  # default must remain OFF
    d_same = distribution_distances(np.array([50, 50, 0]), np.array([50, 50, 0]))
    assert d_same["jsd_base2"] == 0.0
    d_diff = distribution_distances(np.array([100, 0, 0]), np.array([0, 100, 0]))
    assert d_diff["jsd_base2"] == pytest.approx(1.0, abs=1e-5)

    # Shifted log stream: first 20 units are pattern A, next 30 units shift to pattern B
    msgs = [["alpha connected to port <NUM>"] * 5 for _ in range(20)] + [
        ["omega disk failure sector <NUM>"] * 5 for _ in range(30)
    ]
    frozen = simulate_periodic_relearn(msgs, train_units=20, enabled=False)
    relearn = simulate_periodic_relearn(
        msgs, train_units=20, enabled=True, relearn_every_units=5, lookback_units=10
    )
    assert frozen["relearns"] == 0
    assert frozen["novel_rate"] == 1.0
    assert relearn["relearns"] > 0
    assert relearn["novel_rate"] < frozen["novel_rate"]


@pytest.mark.parametrize("dataset", ["openssh", "healthapp", "proxifier"])
def test_compute_drift_local_datasets_or_skip(dataset):
    if not (processed(dataset) / "units.parquet").exists():
        pytest.skip(f"{dataset} processed data not present locally")
    summary = compute_drift(dataset, save=False)
    assert summary["dataset"] == dataset
    assert 0.0 <= summary["train_vs_test_distance"]["jsd_base2"] <= 1.0
