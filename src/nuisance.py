"""Doubly robust (DR) evaluation scores, cross-fitted *inside* each evaluation split.

For every row of validation / test we need AIPW pseudo-outcomes
    psi = mu1 - mu0 + t (y - mu1) / e - (1 - t)(y - mu0) / (1 - e)
whose average over any set of users is a doubly robust estimate of the uplift in that set.

Why cross-fit inside the split (and not reuse models fit on train)? The uplift models in
Step 6 are also fit on train. If the evaluation nuisances came from the same training data,
a T-learner (which *is* mu1 - mu0) would share their fitting noise and look better than it is.
Fitting e, mu0, mu1 on the other half of the evaluation split keeps evaluation independent of
every candidate model.

Also written: psi_ipw = t y / e - (1 - t) y / (1 - e), an assumption-light check that uses no
outcome models (unbiased given the propensity, but noisier).

    python -m src.nuisance        # writes data/processed/{valid,test}_dr.parquet (~4 min)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.ingestion import FEATURE_COLS, OUTCOME_COLS, TREATMENT_COL

CLIP = 0.01


def _lgbm(seed: int, **kw):
    import lightgbm as lgb

    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=2000,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1)
    params.update(kw)
    return lgb.LGBMClassifier(**params)


def fit_nuisance(df: pd.DataFrame, seed: int = 42, verbose: bool = False) -> dict:
    """Fit propensity and per-arm outcome models on df."""
    X = df[FEATURE_COLS]
    t = df[TREATMENT_COL].to_numpy()
    t0 = time.time()
    models = {"propensity": _lgbm(seed, n_estimators=150).fit(X, t)}
    for y in OUTCOME_COLS:
        for arm in (0, 1):
            m = t == arm
            models[f"mu{arm}_{y}"] = _lgbm(seed).fit(X[m], df.loc[m, y].to_numpy())
    if verbose:
        print(f"    nuisance models fitted on {len(df):,} rows ({time.time() - t0:.0f}s)", flush=True)
    return models


def predict_nuisance(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLS]
    out = pd.DataFrame({"e": models["propensity"].predict_proba(X)[:, 1]}, index=df.index)
    for y in OUTCOME_COLS:
        for arm in (0, 1):
            out[f"mu{arm}_{y}"] = models[f"mu{arm}_{y}"].predict_proba(X)[:, 1]
    return out


def add_pseudo_outcomes(df: pd.DataFrame, nu: pd.DataFrame) -> pd.DataFrame:
    """Combine nuisance predictions with observed t, y into AIPW and IPW pseudo-outcomes."""
    t = df[TREATMENT_COL].to_numpy(float)
    e = np.clip(nu["e"].to_numpy(dtype=float), CLIP, 1 - CLIP)
    out = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "e": e})
    for y in OUTCOME_COLS:
        yy = df[y].to_numpy(float)
        mu0, mu1 = nu[f"mu0_{y}"].to_numpy(dtype=float), nu[f"mu1_{y}"].to_numpy(dtype=float)
        out[f"mu0_{y}"], out[f"mu1_{y}"] = mu0, mu1
        out[f"psi_{y}"] = mu1 - mu0 + t * (yy - mu1) / e - (1 - t) * (yy - mu0) / (1 - e)
        out[f"psi_ipw_{y}"] = t * yy / e - (1 - t) * yy / (1 - e)
    return out


def cross_fit_dr(df: pd.DataFrame, n_folds: int = 2, seed: int = 42, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold nuisance predictions within df, then pseudo-outcomes. Folds are random
    and stratified by treatment. Also returns nuisance-model quality on held-out folds."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    df = df.reset_index(drop=True)
    cols = ["e"] + [f"mu{a}_{y}" for y in OUTCOME_COLS for a in (0, 1)]
    nu = pd.DataFrame(np.nan, index=df.index, columns=cols)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(df, df[TREATMENT_COL]):
        models = fit_nuisance(df.iloc[tr], seed, verbose)
        nu.iloc[te] = predict_nuisance(models, df.iloc[te])[cols].to_numpy()
    t = df[TREATMENT_COL].to_numpy()
    quality = {"propensity_auc": float(roc_auc_score(t, nu["e"])),
               "propensity_range": [float(nu["e"].min()), float(nu["e"].max())]}
    for y in OUTCOME_COLS:
        for arm in (0, 1):
            m = t == arm
            quality[f"mu{arm}_{y}_auc"] = float(roc_auc_score(df.loc[m, y], nu.loc[m, f"mu{arm}_{y}"]))
            quality[f"mu{arm}_{y}_mean_pred_vs_obs"] = [float(nu.loc[m, f"mu{arm}_{y}"].mean()), float(df.loc[m, y].mean())]
    return add_pseudo_outcomes(df, nu), quality


def load_dr(split: str, processed_dir=None) -> pd.DataFrame:
    from pathlib import Path

    if processed_dir is None:
        from src.config import load_config
        processed_dir = load_config()["paths"]["processed_dir"]
    p = Path(processed_dir) / f"{split}_dr.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `python -m src.nuisance` first")
    return pd.read_parquet(p)


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.datasets import load_split

    cfg = load_config()
    report = {}
    for split in ("valid", "test"):
        df = load_split(split)
        print(f"{split}: cross-fitting evaluation nuisances on {len(df):,} rows")
        dr, quality = cross_fit_dr(df, seed=cfg["split"]["random_seed"])
        assert (dr["row_id"].to_numpy() == df["row_id"].to_numpy()).all()
        dr.to_parquet(cfg["paths"]["processed_dir"] / f"{split}_dr.parquet", index=False)
        if split == "valid":  # test stays unexamined until the final evaluation (Step 7)
            report[split] = quality
            print(f"  propensity AUC {quality['propensity_auc']:.4f}; outcome AUCs "
                  + ", ".join(f"{k[:-4]} {v:.3f}" for k, v in quality.items() if k.endswith("_auc") and k.startswith("mu")))
            print(f"  mean psi_visit {dr['psi_visit'].mean() * 100:+.3f} pts (IPW {dr['psi_ipw_visit'].mean() * 100:+.3f}); "
                  f"mean psi_conversion {dr['psi_conversion'].mean() * 100:+.4f} pts")
        else:
            report[split] = {"note": "not examined until Step 7"}
            print(f"  test: DR scores written for {len(dr):,} rows (not examined)")
    out = cfg["paths"]["reports_dir"] / "metrics" / "nuisance_quality.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"nuisance quality -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
