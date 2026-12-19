"""Meta-learners for conditional average treatment effects (uplift), on LightGBM.

All learners share one interface:
    model.fit(X, t, y)          X: pre-treatment features, t: 0/1, y: 0/1 outcome
    model.predict(X) -> tau     estimated uplift (probability points) per row

- SLearner : one model f(x, t); tau = f(x, 1) - f(x, 0)
- TLearner : one model per arm; tau = mu1(x) - mu0(x)
- XLearner : T-learner first stage, then models of the imputed effects in each arm,
             blended with the propensity: tau = e(x) tau0(x) + (1 - e(x)) tau1(x)
             (Kunzel et al. 2019). The propensity is estimated, not assumed 0.85 (Step 4).
- DRLearner: regress cross-fitted AIPW pseudo-outcomes on x (Kennedy 2020). Robust to
             either nuisance model being wrong; noisier with rare outcomes.

Early stopping uses an internal slice of the training data, never the validation split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLIP = 0.01


def _split_mask(n: int, frac: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n) < frac


def lgbm_classifier(X, y, seed=42, es_frac=0.1, **kw):
    """Fit an LGBM classifier with early stopping on an internal holdout."""
    import lightgbm as lgb

    params = dict(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=1000,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1)
    params.update(kw)
    hold = _split_mask(len(y), es_frac, seed)
    m = lgb.LGBMClassifier(**params)
    m.fit(X[~hold], y[~hold], eval_set=[(X[hold], y[hold])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def lgbm_regressor(X, y, seed=42, es_frac=0.1, **kw):
    """LGBM regressor for noisy pseudo-outcomes: small trees, large leaves, strong shrinkage."""
    import lightgbm as lgb

    # Leaf size scales with the data: 5,000 rows on the full data, smaller on small samples
    # (a fixed 5,000 would stop a 12k-row control arm from splitting at all).
    leaf = int(min(5000, max(100, len(y) // 200)))
    params = dict(n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=leaf,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=10.0,
                  random_state=seed, verbose=-1)
    params.update(kw)
    hold = _split_mask(len(y), es_frac, seed)
    m = lgb.LGBMRegressor(**params)
    m.fit(X[~hold], y[~hold], eval_set=[(X[hold], y[hold])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def _p1(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


class SLearner:
    name = "S-learner"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
        Xt = X.assign(treatment=np.asarray(t, dtype=np.int8))
        self.model = lgbm_classifier(Xt, y, self.seed)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        return _p1(self.model, X.assign(treatment=np.ones(n, np.int8))) - _p1(self.model, X.assign(treatment=np.zeros(n, np.int8)))


class TLearner:
    name = "T-learner"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
        t = np.asarray(t).astype(bool)
        self.mu0 = lgbm_classifier(X[~t], y[~t], self.seed)
        self.mu1 = lgbm_classifier(X[t], y[t], self.seed)
        return self

    def predict_arms(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return _p1(self.mu0, X), _p1(self.mu1, X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        m0, m1 = self.predict_arms(X)
        return m1 - m0


class XLearner:
    name = "X-learner"

    def __init__(self, seed: int = 42, first_stage: TLearner | None = None):
        self.seed = seed
        self.first_stage = first_stage

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
        t = np.asarray(t).astype(bool)
        y = np.asarray(y, float)
        if self.first_stage is None:
            self.first_stage = TLearner(self.seed).fit(X, t, y)
        m0, m1 = self.first_stage.predict_arms(X)
        d1 = y[t] - m0[t]       # treated: observed minus imputed control outcome
        d0 = m1[~t] - y[~t]     # control: imputed treated outcome minus observed
        self.tau1 = lgbm_regressor(X[t], d1, self.seed)
        self.tau0 = lgbm_regressor(X[~t], d0, self.seed)
        self.prop = lgbm_classifier(X, t.astype(int), self.seed, n_estimators=300, min_child_samples=5000)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        e = np.clip(_p1(self.prop, X), CLIP, 1 - CLIP)
        return e * self.tau0.predict(X) + (1 - e) * self.tau1.predict(X)


class DRLearner:
    name = "DR-learner"

    def __init__(self, seed: int = 42, n_folds: int = 2):
        self.seed, self.n_folds = seed, n_folds

    def pseudo_outcomes(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cross-fitted AIPW pseudo-outcomes on the training data."""
        from sklearn.model_selection import StratifiedKFold

        t = np.asarray(t).astype(int)
        y = np.asarray(y, float)
        e, m0, m1 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        for tr, te in skf.split(X, t):
            Xtr, ttr, ytr = X.iloc[tr], t[tr], y[tr]
            e[te] = _p1(lgbm_classifier(Xtr, ttr, self.seed, n_estimators=300, min_child_samples=5000), X.iloc[te])
            m0[te] = _p1(lgbm_classifier(Xtr[ttr == 0], ytr[ttr == 0], self.seed), X.iloc[te])
            m1[te] = _p1(lgbm_classifier(Xtr[ttr == 1], ytr[ttr == 1], self.seed), X.iloc[te])
        e = np.clip(e, CLIP, 1 - CLIP)
        return m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
        psi = self.pseudo_outcomes(X, t, y)
        self.model = lgbm_regressor(X, psi, self.seed)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)


LEARNERS = {"s_learner": SLearner, "t_learner": TLearner, "x_learner": XLearner, "dr_learner": DRLearner}
