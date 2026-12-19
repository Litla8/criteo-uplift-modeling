import numpy as np
import pandas as pd
import pytest

from src.experiment import (aipw_ate, blanket_targeting_economics, cross_fit_nuisances, difference_in_means,
                            ipw_ate, lin_regression_ate, weighted_smd)
from src.ingestion import FEATURE_COLS
from tests.conftest import make_frame


def _confounded(n=60_000, seed=0):
    """Treatment probability depends on x0, and so does the outcome: naive comparison is biased,
    adjusted estimators should recover the true effect (0.05)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    e = 1 / (1 + np.exp(-(1.0 + 1.2 * X["f0"])))
    t = (rng.random(n) < e).astype(int)
    p = 0.10 + 0.05 * t + 0.12 * (X["f0"] > 0)
    y = (rng.random(n) < p).astype(int)
    return X, t, y, e.to_numpy()


def test_difference_in_means_matches_hand_calc():
    y = np.array([1, 0, 1, 1, 0, 0, 0, 1])
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    r = difference_in_means(y, t)
    assert r["estimate"] == pytest.approx(0.75 - 0.25)
    se = np.sqrt(np.var([1, 0, 1, 1], ddof=1) / 4 + np.var([0, 0, 0, 1], ddof=1) / 4)
    assert r["se"] == pytest.approx(se)
    assert r["relative_lift"]["estimate"] == pytest.approx(2.0)


def test_lin_equals_difference_in_means_without_covariate_signal():
    df = make_frame(n=20_000, seed=2)
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    lin = lin_regression_ate(df[FEATURE_COLS].to_numpy(), y, t, chunk=3_000)
    dm = difference_in_means(y, t)
    assert lin["estimate"] == pytest.approx(dm["estimate"], abs=0.003)
    assert lin["se"] == pytest.approx(dm["se"], rel=0.1)


def test_lin_chunking_does_not_change_result():
    df = make_frame(n=5_000, seed=4)
    a = lin_regression_ate(df[FEATURE_COLS].to_numpy(), df["visit"].to_numpy(), df["treatment"].to_numpy(), chunk=700)
    b = lin_regression_ate(df[FEATURE_COLS].to_numpy(), df["visit"].to_numpy(), df["treatment"].to_numpy(), chunk=10**6)
    assert a["estimate"] == pytest.approx(b["estimate"]) and a["se"] == pytest.approx(b["se"])


def test_adjusted_estimators_remove_confounding():
    X, t, y, e_true = _confounded()
    naive = difference_in_means(y, t)["estimate"]
    assert naive > 0.07  # biased upwards by confounding
    assert ipw_ate(y, t, e_true)["estimate"] == pytest.approx(0.05, abs=0.012)
    assert lin_regression_ate(X.to_numpy(), y, t)["estimate"] == pytest.approx(0.05, abs=0.015)
    nu = cross_fit_nuisances(X, t, {"y": y}, n_folds=2, seed=0)
    r = aipw_ate(y, t, nu["e"], nu["mu"]["y"][0], nu["mu"]["y"][1])
    assert r["lo"] < 0.05 < r["hi"]


def test_ipw_weights_restore_balance():
    X, t, _, e = _confounded()
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    assert abs(weighted_smd(X, t)["f0"]) > 0.3
    assert abs(weighted_smd(X, t, w)["f0"]) < 0.05


def test_blanket_economics_signs(frame):
    dec = {"value_per_conversion": 50.0, "value_per_visit": 1.0, "cost_per_contact": 0.05}
    b = blanket_targeting_economics(frame, dec)
    iv = b["incremental_value_per_user"]["estimate"]
    assert b["net_value_per_targeted_user"]["estimate"] == pytest.approx(iv - 0.05)
    assert b["break_even_cost_per_contact"] == pytest.approx(iv)


def test_aipw_relative_lift_and_prognostic_gap():
    from src.experiment import prognostic_imbalance
    X, t, y, e = _confounded()
    nu = cross_fit_nuisances(X, t, {"y": y}, n_folds=2, seed=0)
    r = aipw_ate(y, t, nu["e"], nu["mu"]["y"][0], nu["mu"]["y"][1])
    rl = r["relative_lift"]
    assert rl["lo"] < rl["estimate"] < rl["hi"]
    assert rl["estimate"] == pytest.approx(r["mean_treatment"] / r["mean_control"] - 1)
    gap = prognostic_imbalance(y, t, nu["mu"]["y"][0])["gap"]
    naive = difference_in_means(y, t)["estimate"]
    assert gap > 0.01 and naive - gap == pytest.approx(r["estimate"], abs=0.015)


def test_blanket_economics_adjusted_uses_psi(frame):
    dec = {"value_per_conversion": 50.0, "value_per_visit": 1.0, "cost_per_contact": 0.05}
    n = len(frame)
    psi = {"visit": np.full(n, 0.01), "conversion": np.full(n, 0.001)}
    b = blanket_targeting_economics(frame, dec, psi)
    assert b["method"] == "aipw"
    assert b["incremental_value_per_user"]["estimate"] == pytest.approx(0.06)
    assert b["cost_per_incremental_conversion"]["estimate"] == pytest.approx(50.0)
