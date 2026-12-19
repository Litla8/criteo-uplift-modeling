import numpy as np
import pandas as pd
import pytest

from src.ingestion import FEATURE_COLS
from src.segments import assign_segments, coverage_check, potential_outcome_mix, segment_table


def test_assign_segments_rules():
    mu0 = np.array([0.01, 0.30, 0.02, 0.40, 0.30])
    mu1 = np.array([0.05, 0.305, 0.021, 0.39, 0.29])
    seg = assign_segments(mu0, mu1, 0.01, -0.002, 0.10)
    assert seg.tolist() == ["persuadable", "sure_thing", "lost_cause", "sleeping_dog", "sleeping_dog"]


def test_potential_outcome_mix_sums_to_one():
    rng = np.random.default_rng(0)
    mu0, mu1 = rng.random(1000), rng.random(1000)
    mix = potential_outcome_mix(mu0, mu1)
    assert np.allclose(mix.sum(axis=1), 1.0)
    assert (mix >= 0).all().all()
    # a user certain to visit with ads and never without is a pure persuadable
    one = potential_outcome_mix(np.array([0.0]), np.array([1.0]))
    assert one["p_persuadable"].iloc[0] == 1.0


def _frame(n=20_000, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    mu0 = np.clip(0.02 + 0.2 * (X["f1"] > 1), 0, 1).to_numpy()
    tau = np.where(X["f0"] > 1, 0.05, 0.0)
    psi_v = tau + rng.normal(0, 0.3, n)
    dr = pd.DataFrame({"psi_visit": psi_v, "psi_conversion": tau / 10 + rng.normal(0, 0.03, n)})
    return X, mu0, mu0 + tau, dr


def test_segment_table_measures_persuadables():
    X, mu0, mu1, dr = _frame()
    seg = assign_segments(mu0, mu1)
    t = segment_table(seg, mu0, mu1, dr)
    assert t["share"].sum() == pytest.approx(1.0)
    assert t.loc["persuadable", "measured_uplift"] == pytest.approx(0.05, abs=0.02)
    assert t.loc["persuadable", "share_of_incremental_visits"] > 0.5


def test_coverage_check_shapes():
    X, mu0, mu1, dr = _frame()
    cov = coverage_check(X, mu0, mu1 - mu0, dr, budget=0.1)
    assert set(cov["grouping"]) == {"baseline decile", "f3 bin", "f6 bin", "f8 bin", "f9 bin"}
    assert cov["share_targeted"].between(0, 1).all()
    assert "underserved_flag" in cov
