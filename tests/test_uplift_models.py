import numpy as np
import pandas as pd
import pytest

from src.ingestion import FEATURE_COLS
from src.train_uplift import uplift_calibration
from src.uplift_models import DRLearner, SLearner, TLearner, XLearner

pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def hetero():
    """Uplift depends on f0 (0 or 0.12), baseline on f1; treatment 85%."""
    rng = np.random.default_rng(0)
    n = 80_000
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    t = (rng.random(n) < 0.85).astype(int)
    tau = np.where(X["f0"] > 0.5, 0.12, 0.0)
    base = 0.05 + 0.05 * (X["f1"] > 0)
    y = (rng.random(n) < base + t * tau).astype(int)
    return X, t, y, tau


@pytest.mark.parametrize("cls", [SLearner, TLearner, XLearner, DRLearner])
def test_learner_recovers_heterogeneity(hetero, cls):
    X, t, y, tau = hetero
    pred = cls(seed=0).fit(X, t, y).predict(X)
    assert pred.shape == (len(X),)
    hi, lo = pred[tau > 0].mean(), pred[tau == 0].mean()
    assert hi - lo > 0.04, (cls.name, hi, lo)
    assert np.corrcoef(pred, tau)[0, 1] > 0.4


def test_xlearner_reuses_first_stage(hetero):
    X, t, y, _ = hetero
    tl = TLearner(seed=0).fit(X, t, y)
    xl = XLearner(seed=0, first_stage=tl).fit(X, t, y)
    assert xl.first_stage is tl


def test_uplift_calibration_shape():
    rng = np.random.default_rng(1)
    tau = rng.random(10_000)
    psi = tau + rng.normal(0, 0.1, 10_000)
    c = uplift_calibration(tau, psi, n_bins=5)
    assert len(c) == 5 and c.loc[0, "pred"] > c.loc[4, "pred"]
    assert np.allclose(c["pred"], c["measured"], atol=0.02)
