import numpy as np
import pandas as pd
import pytest

from src.eda import binned_uplift, diff_ci, make_bins, rate_ci, smd_by_group, smd_null_sd, treatment_predictability


def test_rate_ci_contains_rate_and_is_bounded():
    p, lo, hi = rate_ci(3, 1000)
    assert p == pytest.approx(0.003)
    assert 0 <= lo < p < hi < 1


def test_rate_ci_zero_successes():
    p, lo, hi = rate_ci(0, 500)
    assert p == 0 and lo == pytest.approx(0, abs=1e-12) and hi > 0


def test_diff_ci_known_values():
    d = diff_ci(50, 1000, 40, 1000)
    assert d["uplift"] == pytest.approx(0.01)
    se = np.sqrt(0.05 * 0.95 / 1000 + 0.04 * 0.96 / 1000)
    assert d["se"] == pytest.approx(se)
    assert d["lo"] == pytest.approx(0.01 - 1.959964 * se, rel=1e-5)


def test_make_bins_keeps_ties_together():
    x = pd.Series([0.0] * 80 + list(range(1, 21)), dtype=float)
    b = make_bins(x, 10)
    assert b[x == 0].nunique() == 1  # the tie is one bin
    assert b.nunique() < 10


def test_binned_uplift_recovers_heterogeneity():
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.random(n)
    t = (rng.random(n) < 0.85).astype(int)
    p = 0.04 + t * np.where(x > 0.5, 0.04, 0.0)  # uplift only in the top half
    df = pd.DataFrame({"f0": x, "treatment": t, "visit": (rng.random(n) < p).astype(int)})
    tab = binned_uplift(df, "f0", n_bins=2, min_rows=100)
    assert len(tab) == 2
    low, high = tab.sort_values("bin")["uplift"].tolist()
    assert abs(low) < 0.005 and high == pytest.approx(0.04, abs=0.006)
    assert tab["share"].sum() == pytest.approx(1.0)


def test_binned_uplift_drops_small_bins(frame):
    assert binned_uplift(frame, "f0", n_bins=10, min_rows=10_000).empty


def test_smd_by_group_detects_shift(frame):
    g = frame["treatment"] == 1
    frame.loc[g, "f1"] += 2
    smd = smd_by_group(frame, g)
    assert smd["f1"] > 1 and abs(smd["f0"]) < 0.15
    assert smd_null_sd(100, 100) == pytest.approx(np.sqrt(0.02))


def test_randomised_treatment_is_unpredictable(frame):
    res = treatment_predictability(frame, seed=0)
    assert 0.4 < res["auc"] < 0.6
