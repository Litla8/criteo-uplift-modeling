import numpy as np
import pandas as pd
import pytest

from src.policy import (best_budget, bootstrap_policies, net_value_curve, policy_summary, sensitivity, top_k_mask,
                        value_pseudo_outcome, value_score)

DEC = {"value_per_conversion": 50.0, "value_per_visit": 1.0, "cost_per_contact": 0.05}


def _dr(n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    good = np.arange(n) < n // 5                     # first 20% are worth targeting
    return pd.DataFrame({"psi_visit": np.where(good, 0.05, 0.0) + rng.normal(0, 0.01, n),
                         "psi_conversion": np.where(good, 0.004, 0.0) + rng.normal(0, 0.0005, n)}), good


def test_value_pseudo_outcome_and_score():
    dr, _ = _dr(10)
    phi = value_pseudo_outcome(dr, DEC)
    assert np.allclose(phi, 50 * dr["psi_conversion"] + dr["psi_visit"])
    assert value_score(np.array([0.01]), np.array([0.001]), DEC)[0] == pytest.approx(0.06)


def test_best_budget_finds_the_valuable_users():
    dr, good = _dr()
    phi = value_pseudo_outcome(dr, DEC)
    curve = net_value_curve(good.astype(float), phi, 0.05)
    bb = best_budget(curve)
    assert bb["fraction"] == pytest.approx(0.2, abs=0.01)
    assert curve["net_value"].iloc[0] == 0
    assert curve["net_value"].iloc[-1] == pytest.approx((phi - 0.05).mean() * 1e6)


def test_policy_summary_arithmetic():
    n = 1000
    dr = pd.DataFrame({"psi_visit": np.full(n, 0.02), "psi_conversion": np.full(n, 0.001)})
    r = policy_summary(top_k_mask(np.arange(n), 0.1), dr, DEC)
    assert r["contacts"] == pytest.approx(100_000)
    assert r["net_value"] == pytest.approx(100_000 * (0.02 + 0.05 - 0.05))
    assert r["cost_per_incremental_conversion"] == pytest.approx(50.0)


def test_bootstrap_policies_centred():
    dr, good = _dr()
    phi = value_pseudo_outcome(dr, DEC)
    b = bootstrap_policies({"good": good, "all": np.ones(len(good), bool)}, phi, 0.05, n_boot=50)
    point = ((phi - 0.05)[good]).sum() / len(phi) * 1e6
    assert b["good"].mean() == pytest.approx(point, rel=0.05)
    assert (b["good"] > b["all"]).mean() > 0.95


def test_sensitivity_grid():
    dr, good = _dr()
    tau = (np.where(good, 0.05, 0.0), np.where(good, 0.004, 0.0))
    s = sensitivity(None, dr, values_conv=(25, 50), costs=(0.05, 0.5), tau=tau)
    assert len(s) == 4
    # at a very high cost targeting nobody (or few) beats targeting everyone
    hi = s[(s.cost_per_contact == 0.5)]
    assert (hi["best_net_value"] >= hi["target_everyone_net_value"]).all()
