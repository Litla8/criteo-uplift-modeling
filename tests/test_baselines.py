import numpy as np
import pandas as pd
import pytest

from src.nuisance import cross_fit_dr
from src.train_baselines import calibration_table, classification_metrics, policy_value, run
from tests.conftest import make_frame

pytest.importorskip("lightgbm")

DECISION = {"value_per_conversion": 50.0, "value_per_visit": 1.0, "cost_per_contact": 0.05}


@pytest.fixture(scope="module")
def pipeline():
    tr = make_frame(n=30_000, seed=5); tr.insert(0, "row_id", np.arange(len(tr)))
    va = make_frame(n=10_000, seed=6); va.insert(0, "row_id", np.arange(len(va)))
    dr, quality = cross_fit_dr(va, seed=0, verbose=False)
    assert 0.3 < quality["propensity_auc"] < 0.7
    return tr, va, dr


def test_dr_frame_columns_and_alignment(pipeline):
    _, va, dr = pipeline
    assert (dr["row_id"] == va["row_id"]).all()
    for c in ("e", "mu0_visit", "mu1_visit", "psi_visit", "psi_conversion", "psi_ipw_visit"):
        assert c in dr and np.isfinite(dr[c]).all()
    assert dr["e"].between(0.01, 0.99).all()
    # mean pseudo-outcome ~ ATE on visit in the synthetic data (true effect is positive)
    assert dr["psi_visit"].mean() > 0


def test_run_produces_all_baselines(pipeline):
    tr, va, dr = pipeline
    out = run(tr, va, dr, DECISION, ks=(0.1, 0.3), seed=0, verbose=False)
    res = out["results"]
    assert set(res["uplift"]["visit"]) == {"random", "response_treated", "response_all"}
    assert "response_all_conversion" in res["classification"]
    assert len(res["policy"]["random_visit"]) == 2


def test_policy_value_arithmetic():
    n = 1000
    dr = pd.DataFrame({"psi_visit": np.full(n, 0.02), "psi_conversion": np.full(n, 0.001)})
    r = policy_value(np.arange(n), dr, DECISION, 0.1)
    assert r["contacts"] == pytest.approx(100_000)
    assert r["incremental_visits"] == pytest.approx(2_000)
    assert r["incremental_conversions"] == pytest.approx(100)
    assert r["net_value"] == pytest.approx(2_000 + 50 * 100 - 0.05 * 100_000)


def test_classification_helpers():
    y = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1])
    p = np.linspace(0.05, 0.95, 10)
    m = classification_metrics(y, p)
    assert 0.5 < m["auc"] <= 1
    assert calibration_table(y, p, 2)["n"].sum() == 10
