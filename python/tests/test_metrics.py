import numpy as np

from jepa_pusht.metrics import bootstrap_interval, summarize_success, wilson_interval


def test_wilson_known_bounds() -> None:
    low, high = wilson_interval(48, 50)
    assert 0.0 <= low < 0.96 < high <= 1.0
    low0, high0 = wilson_interval(0, 10)
    assert low0 == 0.0
    assert high0 > 0.0


def test_bootstrap_reproducible() -> None:
    outcomes = np.array([1, 0, 1, 1, 0, 1, 1, 1], dtype=np.int32)
    a = bootstrap_interval(outcomes, n_boot=500, seed=0)
    b = bootstrap_interval(outcomes, n_boot=500, seed=0)
    assert a == b
    summary = summarize_success(outcomes, seed=0)
    assert summary["success_rate"] == 0.75
    assert summary["wilson_low"] < summary["success_rate"] < summary["wilson_high"]
