"""Experimental (average) treatment-effect estimates with uncertainty.

Primary estimate: difference in means between randomised arms (intent to treat).
Robustness checks, because Step 2 found a small residual covariate imbalance:
  - Lin (2013) regression adjustment: OLS of y on t, centred X and t x centred X,
    heteroskedasticity-robust (HC1) standard errors. Computed in chunks for 14M rows.
  - IPW (Hajek): weights from a cross-fitted propensity model.
  - AIPW (doubly robust): cross-fitted propensity + outcome models.
Result on the full data (see docs/04_experiment_estimates.md): the three adjusted estimators
agree with each other and are ~28% below the simple difference, because the treated group is
slightly enriched in users who visit more anyway. AIPW is therefore the primary estimate.

Run from the project root:
    python -m src.experiment            # full data (~3 min)
    python -m src.experiment --sample   # 10% sample (fast)
Writes reports/metrics/experiment_estimates.json and reports/figures/10_ate_estimates.png.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.ingestion import FEATURE_COLS, TREATMENT_COL

Z95 = float(stats.norm.ppf(0.975))


def _ci(est: float, se: float) -> dict:
    return {"estimate": float(est), "se": float(se), "lo": float(est - Z95 * se), "hi": float(est + Z95 * se),
            "p_value": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float("nan")}


# ------------------------------------------------------------------ difference in means
def difference_in_means(y: np.ndarray, t: np.ndarray) -> dict:
    """ITT effect with Neyman (unpooled) standard error, plus relative lift with a
    delta-method CI on the log risk ratio. Works for binary or continuous y."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t).astype(bool)
    y1, y0 = y[t], y[~t]
    m1, m0 = y1.mean(), y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    out = {"mean_treatment": float(m1), "mean_control": float(m0),
           "n_treatment": int(len(y1)), "n_control": int(len(y0)), **_ci(m1 - m0, se)}
    if m0 > 0 and m1 > 0:
        se_log = np.sqrt(y1.var(ddof=1) / (len(y1) * m1**2) + y0.var(ddof=1) / (len(y0) * m0**2))
        log_rr = np.log(m1 / m0)
        out["relative_lift"] = {"estimate": float(m1 / m0 - 1),
                                "lo": float(np.exp(log_rr - Z95 * se_log) - 1),
                                "hi": float(np.exp(log_rr + Z95 * se_log) - 1)}
    return out


# ------------------------------------------------------------------ Lin regression adjustment
def lin_regression_ate(X: np.ndarray, y: np.ndarray, t: np.ndarray, chunk: int = 1_000_000) -> dict:
    """Lin (2013) estimator: y ~ 1 + t + Xc + t*Xc with Xc = X - mean(X); the t coefficient
    is the ATE. HC1 robust SE. X'X and the sandwich 'meat' are accumulated in chunks, so
    memory stays around one chunk of the design matrix."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n, k = X.shape
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0  # scaling only improves conditioning; it does not change the t coefficient

    def design(i, j):
        xc = (X[i:j] - mu) / sd
        tt = t[i:j, None]
        return np.hstack([np.ones((j - i, 1)), tt, xc, tt * xc])

    p = 2 + 2 * k
    xtx, xty = np.zeros((p, p)), np.zeros(p)
    for i in range(0, n, chunk):
        D = design(i, min(i + chunk, n))
        xtx += D.T @ D
        xty += D.T @ y[i:i + chunk]
    beta = np.linalg.solve(xtx, xty)
    meat = np.zeros((p, p))
    for i in range(0, n, chunk):
        D = design(i, min(i + chunk, n))
        e = y[i:i + chunk] - D @ beta
        De = D * e[:, None]
        meat += De.T @ De
    bread = np.linalg.inv(xtx)
    cov = bread @ meat @ bread * n / (n - p)
    return _ci(beta[1], np.sqrt(cov[1, 1]))


# ------------------------------------------------------------------ cross-fitted IPW / AIPW
def _hgb(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    # Strong regularisation: we want smooth nuisance estimates, not a perfect fit.
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                          min_samples_leaf=2000, early_stopping=False, random_state=seed)


def cross_fit_nuisances(
    X: pd.DataFrame, t: np.ndarray, outcomes: dict[str, np.ndarray], n_folds: int = 2, seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Out-of-fold propensity e(x) and per-arm outcome predictions mu0(x), mu1(x)
    for each outcome. Every row is predicted by models that never saw it."""
    n = len(t)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, size=n)
    t = np.asarray(t).astype(int)
    e = np.zeros(n)
    mu = {name: {0: np.zeros(n), 1: np.zeros(n)} for name in outcomes}
    t0 = time.time()
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        e[te] = _hgb(seed).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
        for name, y in outcomes.items():
            for arm in (0, 1):
                m = tr & (t == arm)
                mu[name][arm][te] = _hgb(seed).fit(X[m], y[m]).predict_proba(X[te])[:, 1]
        if verbose:
            print(f"  fold {f + 1}/{n_folds} done ({time.time() - t0:.0f}s)", flush=True)
    return {"e": e, "mu": mu}


def ipw_ate(y: np.ndarray, t: np.ndarray, e: np.ndarray, clip: float = 0.01) -> dict:
    """Hajek (normalised) inverse-propensity-weighted ATE with an influence-function SE."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    e = np.clip(e, clip, 1 - clip)
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = (w1 * y).sum() / w1.sum(), (w0 * y).sum() / w0.sum()
    n = len(y)
    psi = w1 * (y - m1) / w1.mean() - w0 * (y - m0) / w0.mean()
    return _ci(m1 - m0, psi.std(ddof=1) / np.sqrt(n))


def aipw_scores(y, t, e, mu0, mu1, clip: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Doubly robust pseudo-outcomes for the mean under treatment (phi1) and control (phi0).
    Their difference is the AIPW influence score; their means are adjusted arm means."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    e = np.clip(e, clip, 1 - clip)
    phi1 = mu1 + t * (y - mu1) / e
    phi0 = mu0 + (1 - t) * (y - mu0) / (1 - e)
    return phi1, phi0


def aipw_ate(y: np.ndarray, t: np.ndarray, e: np.ndarray, mu0: np.ndarray, mu1: np.ndarray,
             clip: float = 0.01) -> dict:
    """Augmented IPW (doubly robust) ATE; SE from the efficient influence function.
    Also returns adjusted arm means and the relative lift (delta-method CI)."""
    phi1, phi0 = aipw_scores(y, t, e, mu0, mu1, clip)
    psi = phi1 - phi0
    n = len(psi)
    out = _ci(psi.mean(), psi.std(ddof=1) / np.sqrt(n))
    m1, m0 = phi1.mean(), phi0.mean()
    out.update(mean_treatment=float(m1), mean_control=float(m0))
    if m0 > 0 and m1 > 0:
        # log(m1/m0) influence: phi1/m1 - phi0/m0
        se_log = np.std(phi1 / m1 - phi0 / m0, ddof=1) / np.sqrt(n)
        lr = np.log(m1 / m0)
        out["relative_lift"] = {"estimate": float(m1 / m0 - 1), "lo": float(np.exp(lr - Z95 * se_log) - 1),
                                "hi": float(np.exp(lr + Z95 * se_log) - 1)}
    return out


def prognostic_imbalance(y: np.ndarray, t: np.ndarray, mu0: np.ndarray) -> dict:
    """Mean predicted outcome *without* treatment (out-of-fold control model) in each arm.
    Under clean randomisation the two are equal; a gap is the bias of the simple difference."""
    t = np.asarray(t).astype(bool)
    return {"treated": float(mu0[t].mean()), "control": float(mu0[~t].mean()),
            "gap": float(mu0[t].mean() - mu0[~t].mean())}


def weighted_smd(X: pd.DataFrame, t: np.ndarray, w: np.ndarray | None = None) -> pd.Series:
    """SMD per feature, optionally with weights (to show IPW restores balance)."""
    t = np.asarray(t).astype(bool)
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    out = {}
    for c in X.columns:
        x = X[c].to_numpy(dtype=float)
        m1 = np.average(x[t], weights=w[t])
        m0 = np.average(x[~t], weights=w[~t])
        v1 = np.average((x[t] - m1) ** 2, weights=w[t])
        v0 = np.average((x[~t] - m0) ** 2, weights=w[~t])
        out[c] = float((m1 - m0) / np.sqrt((v1 + v0) / 2)) if v1 + v0 > 0 else 0.0
    return pd.Series(out)


# ------------------------------------------------------------------ business view
def value_per_user(df: pd.DataFrame, value_per_conversion: float, value_per_visit: float) -> np.ndarray:
    return value_per_conversion * df["conversion"].to_numpy(float) + value_per_visit * df["visit"].to_numpy(float)


def blanket_targeting_economics(df: pd.DataFrame, decision: dict, psi: dict[str, np.ndarray] | None = None) -> dict:
    """What happens if we target everyone? Incremental value per user, net of contact cost,
    and cost per incremental conversion, all with 95% CIs.
    With `psi` (AIPW influence scores per outcome) the estimates are covariate-adjusted;
    without it they are simple differences in means."""
    t = df[TREATMENT_COL].to_numpy()
    cost = decision["cost_per_contact"]
    if psi is None:
        v = value_per_user(df, decision["value_per_conversion"], decision["value_per_visit"])
        dv = difference_in_means(v, t)
        conv = difference_in_means(df["conversion"].to_numpy(), t)
    else:
        n = len(t)
        pv = decision["value_per_conversion"] * psi["conversion"] + decision["value_per_visit"] * psi["visit"]
        dv = _ci(pv.mean(), pv.std(ddof=1) / np.sqrt(n))
        conv = _ci(psi["conversion"].mean(), psi["conversion"].std(ddof=1) / np.sqrt(n))
    net = {k: dv[k] - cost for k in ("estimate", "lo", "hi")}
    return {
        "method": "difference_in_means" if psi is None else "aipw",
        "assumptions": {k: decision[k] for k in ("value_per_conversion", "value_per_visit", "cost_per_contact")},
        "incremental_value_per_user": {k: dv[k] for k in ("estimate", "lo", "hi", "se")},
        "net_value_per_targeted_user": net,
        "cost_per_incremental_conversion": {
            "estimate": cost / conv["estimate"], "lo": cost / conv["hi"], "hi": cost / conv["lo"]},
        "break_even_cost_per_contact": dv["estimate"],
        "net_value_if_all_users_targeted": net["estimate"] * len(df),
    }


# ------------------------------------------------------------------ orchestration
def estimate_all(df: pd.DataFrame, decision: dict, n_folds: int = 2, seed: int = 42, verbose: bool = True) -> dict:
    X = df[FEATURE_COLS]
    t = df[TREATMENT_COL].to_numpy()
    outcomes = {y: df[y].to_numpy(dtype=np.int8) for y in ("visit", "conversion")}
    res: dict = {"n_rows": int(len(df)), "outcomes": {}}

    if verbose:
        print("cross-fitting propensity and outcome models ...", flush=True)
    nu = cross_fit_nuisances(X, t, outcomes, n_folds=n_folds, seed=seed, verbose=verbose)
    from sklearn.metrics import roc_auc_score

    e = nu["e"]
    res["propensity"] = {
        "auc_out_of_fold": float(roc_auc_score(t, e)),
        "quantiles": {str(q): float(np.quantile(e, q)) for q in (0.0, 0.01, 0.5, 0.99, 1.0)},
        "share_clipped": float(((e < 0.01) | (e > 0.99)).mean()),
    }
    ec = np.clip(e, 0.01, 0.99)
    w = np.where(t == 1, 1 / ec, 1 / (1 - ec))
    res["balance"] = {
        "smd_unweighted": weighted_smd(X, t).round(5).to_dict(),
        "smd_ipw": weighted_smd(X, t, w).round(5).to_dict(),
    }
    psi = {}
    res["prognostic_imbalance"] = {}
    for name, y in outcomes.items():
        if verbose:
            print(f"estimating effects on {name} ...", flush=True)
        mu0, mu1 = nu["mu"][name][0], nu["mu"][name][1]
        res["outcomes"][name] = {
            "difference_in_means": difference_in_means(y, t),
            "lin_regression": lin_regression_ate(X.to_numpy(), y, t),
            "ipw": ipw_ate(y, t, e),
            "aipw": aipw_ate(y, t, e, mu0, mu1),
        }
        res["prognostic_imbalance"][name] = prognostic_imbalance(y, t, mu0)
        phi1, phi0 = aipw_scores(y, t, e, mu0, mu1)
        psi[name] = phi1 - phi0
    res["primary_estimator"] = "aipw"
    res["blanket_targeting"] = blanket_targeting_economics(df, decision, psi)
    res["blanket_targeting_unadjusted"] = blanket_targeting_economics(df, decision)
    return res


def plot_estimates(res: dict, path) -> None:
    import matplotlib.pyplot as plt

    methods = [("difference_in_means", "difference in means (unadjusted)"), ("lin_regression", "Lin regression adjustment"),
               ("ipw", "IPW (cross-fitted propensity)"), ("aipw", "AIPW, doubly robust (primary)")]
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, outcome in zip(axes, ("visit", "conversion")):
        est = res["outcomes"][outcome]
        for i, (key, label) in enumerate(methods):
            r = est[key]
            y = len(methods) - 1 - i
            ax.errorbar(r["estimate"] * 100, y, xerr=[[(r["estimate"] - r["lo"]) * 100], [(r["hi"] - r["estimate"]) * 100]],
                        fmt="o", color=colors[i], ms=7, capsize=4, lw=2)
            ax.text(r["hi"] * 100, y, f"  {r['estimate'] * 100:.3f}", fontsize=8, color="#666666", va="center")
        ax.set_yticks(range(len(methods)), [m[1] for m in methods][::-1] if ax is axes[0] else [""] * len(methods))
        lo = min(est[k]["lo"] for k, _ in methods) * 100
        hi = max(est[k]["hi"] for k, _ in methods) * 100
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.18 * (hi - lo))
        ax.set_ylim(-0.6, len(methods) - 0.4)
        ax.set_title(f"ATE on {outcome} (percentage points, 95% CI)")
        ax.grid(axis="y", visible=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    gaps = [1 - res["outcomes"][o]["aipw"]["estimate"] / res["outcomes"][o]["difference_in_means"]["estimate"]
            for o in ("visit", "conversion")]
    fig.suptitle("Adjusted estimates agree with each other and sit below the simple difference "
                 f"(visit -{gaps[0]:.0%}, conversion -{gaps[1]:.0%})", y=1.06)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_summary(res: dict) -> None:
    print(f"\n=== experimental estimates ({res['n_rows']:,} rows) ===")
    p = res["propensity"]
    print(f"propensity AUC (out of fold) {p['auc_out_of_fold']:.4f}; range {p['quantiles']['0.0']:.3f}-{p['quantiles']['1.0']:.3f}")
    for name, est in res["outcomes"].items():
        dm = est["difference_in_means"]
        rl = dm["relative_lift"]
        print(f"\n{name}: control {dm['mean_control']:.5f}  treatment {dm['mean_treatment']:.5f}  "
              f"relative lift {rl['estimate']:+.1%} ({rl['lo']:+.1%}, {rl['hi']:+.1%})")
        for k, r in est.items():
            print(f"  {k:<20} {r['estimate'] * 100:+.4f} pts  95% CI ({r['lo'] * 100:+.4f}, {r['hi'] * 100:+.4f})  "
                  f"p={r['p_value']:.2g}")
    for name, g in res["prognostic_imbalance"].items():
        print(f"predicted {name} rate without ads: treated {g['treated']:.5f} vs control {g['control']:.5f} "
              f"(gap {g['gap'] * 100:+.4f} pts = bias of the simple difference)")
    b = res["blanket_targeting"]
    nv, cpc = b["net_value_per_targeted_user"], b["cost_per_incremental_conversion"]
    print(f"\ntarget everyone (AIPW): net value per user {nv['estimate']:+.4f} ({nv['lo']:+.4f}, {nv['hi']:+.4f}); "
          f"cost per incremental conversion {cpc['estimate']:.1f} ({cpc['lo']:.1f}-{cpc['hi']:.1f}); "
          f"break-even contact cost {b['break_even_cost_per_contact']:.4f}")


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.ingestion import load_data

    cfg = load_config()
    use_sample = "--sample" in argv
    df = load_data(sample=use_sample)
    res = estimate_all(df, cfg["decision"], seed=cfg["split"]["random_seed"])
    res["data"] = "sample" if use_sample else "full"
    print_summary(res)
    out = cfg["paths"]["reports_dir"] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    name = "experiment_estimates_sample.json" if use_sample else "experiment_estimates.json"
    (out / name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    fig_dir = cfg["paths"]["reports_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not use_sample:
        plot_estimates(res, fig_dir / "10_ate_estimates.png")
    print(f"\nreport -> {out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
