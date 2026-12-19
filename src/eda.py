"""Reusable helpers for experiment analysis and EDA (used by the notebook and later steps).

- rate_ci / diff_ci          outcome rates and treatment-control differences with CIs
- binned_uplift              uplift (T - C outcome rate) inside bins of one feature
- smd_by_group               standardised mean differences between two groups
- treatment_predictability   can the features predict treatment? (AUC ~ 0.5 if randomised)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.ingestion import FEATURE_COLS, TREATMENT_COL


def rate_ci(successes: int, n: int, level: float = 0.95) -> tuple[float, float, float]:
    """Proportion with a Wilson score interval (behaves well for rare outcomes)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + level / 2)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, centre - half, centre + half


def diff_ci(s_t: int, n_t: int, s_c: int, n_c: int, level: float = 0.95) -> dict:
    """Difference in proportions (treatment - control) with a Wald CI and its standard error.
    With millions of rows the normal approximation is accurate; small bins get wide CIs."""
    z = stats.norm.ppf(0.5 + level / 2)
    pt, pc = s_t / n_t, s_c / n_c
    se = np.sqrt(pt * (1 - pt) / n_t + pc * (1 - pc) / n_c)
    d = pt - pc
    return {"rate_t": pt, "rate_c": pc, "uplift": d, "se": se, "lo": d - z * se, "hi": d + z * se}


def make_bins(x: pd.Series, n_bins: int = 10) -> pd.Series:
    """Quantile bins on *values* (ties stay together). Coarse features with a dominant value
    get fewer, unequal bins instead of arbitrary splits inside a tie."""
    return pd.qcut(x, n_bins, labels=False, duplicates="drop")


def binned_uplift(
    df: pd.DataFrame,
    feature: str,
    outcome: str = "visit",
    n_bins: int = 10,
    min_rows: int = 1000,
) -> pd.DataFrame:
    """Per-bin treatment/control outcome rates and uplift with 95% CIs.
    Bins with fewer than `min_rows` users in either arm are dropped."""
    b = make_bins(df[feature], n_bins)
    g = df.groupby([b, df[TREATMENT_COL]], observed=True)[outcome].agg(["sum", "size"]).unstack(TREATMENT_COL)
    rows = []
    for bin_id, r in g.iterrows():
        n_c, n_t = r[("size", 0)], r[("size", 1)]
        if pd.isna(n_c) or pd.isna(n_t) or min(n_c, n_t) < min_rows:
            continue
        d = diff_ci(int(r[("sum", 1)]), int(n_t), int(r[("sum", 0)]), int(n_c))
        mask = b == bin_id
        rows.append({
            "feature": feature,
            "bin": int(bin_id),
            "x_min": float(df.loc[mask, feature].min()),
            "x_max": float(df.loc[mask, feature].max()),
            "n": int(n_c + n_t),
            "share": float((n_c + n_t) / len(df)),
            **d,
        })
    return pd.DataFrame(rows)


def smd_by_group(df: pd.DataFrame, group: pd.Series, features: list[str] = FEATURE_COLS) -> pd.Series:
    """SMD of each feature between group==True and group==False."""
    g = np.asarray(group, dtype=bool)
    out = {}
    for c in features:
        x = df[c].to_numpy(dtype="float64")
        a, b = x[g], x[~g]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        out[c] = float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
    return pd.Series(out)


def smd_null_sd(n_a: int, n_b: int) -> float:
    """Approximate standard deviation of an SMD under pure chance (no real difference)."""
    return float(np.sqrt(1 / n_a + 1 / n_b))


def treatment_predictability(
    df: pd.DataFrame,
    features: list[str] = FEATURE_COLS,
    seed: int = 42,
    test_size: float = 0.3,
) -> dict:
    """Fit a classifier that tries to predict treatment from the features.
    Under clean randomisation the held-out AUC is ~0.5. We also fit the same model on
    shuffled labels to show what 'pure chance' looks like at this sample size."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = df[features], df[TREATMENT_COL].to_numpy()
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xa, ya)
    p = model.predict_proba(Xb)[:, 1]
    rng = np.random.default_rng(seed)
    null = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xa, rng.permutation(ya))
    return {
        "auc": float(roc_auc_score(yb, p)),
        "auc_shuffled_labels": float(roc_auc_score(yb, null.predict_proba(Xb)[:, 1])),
        "propensity_quantiles": {str(q): float(np.quantile(p, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
        "n_test": int(len(yb)),
    }
