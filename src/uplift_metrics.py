"""Uplift evaluation: does a score rank users by their *incremental* response?

Ordinary AUC can't answer that, because no user's individual uplift is observed. Instead we
sort users by score, target the top k%, and estimate the incremental outcomes gained there.

Two estimators of "incremental outcomes in the top k":
- standard (naive): N_k x (treated rate - control rate) within the top k. This is the usual
  uplift / Qini curve; it assumes treatment is randomised within every segment.
- doubly robust (dr): sum of AIPW pseudo-outcomes psi_i over the top k. Unbiased under the
  small residual imbalance found in Step 4, so it is the primary estimator here.

Curves are reported as cumulative incremental outcomes per user of the whole population, so
the value at fraction 1.0 is the ATE and the random-targeting line is a straight diagonal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Z95 = float(stats.norm.ppf(0.975))


def _order(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices sorted by descending score; ties broken randomly (not by row order)."""
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(score))
    return np.lexsort((jitter, -np.asarray(score, dtype=float)))


def uplift_curve(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, psi: np.ndarray | None = None,
    n_points: int = 101, seed: int = 0,
) -> pd.DataFrame:
    """Cumulative incremental outcomes per user when targeting the top fraction by score.
    Columns: fraction, gain_naive, and gain_dr if psi is given."""
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    n = len(y)
    idx = _order(score, seed)
    ys, ts = y[idx], t[idx]
    cy_t = np.cumsum(ys * ts)
    cy_c = np.cumsum(ys * (1 - ts))
    cn_t = np.cumsum(ts)
    cn_c = np.cumsum(1 - ts)
    ks = np.unique(np.linspace(0, n, n_points).round().astype(int))
    rows = {"fraction": ks / n}
    k = np.maximum(ks - 1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(cn_t[k] > 0, cy_t[k] / cn_t[k], 0.0)
        rate_c = np.where(cn_c[k] > 0, cy_c[k] / cn_c[k], 0.0)
    gain = ks * (rate_t - rate_c) / n
    gain[ks == 0] = 0.0
    rows["gain_naive"] = gain
    if psi is not None:
        cpsi = np.concatenate([[0.0], np.cumsum(np.asarray(psi, float)[idx])])
        rows["gain_dr"] = cpsi[ks] / n
    return pd.DataFrame(rows)


def area_above_random(curve: pd.DataFrame, col: str) -> float:
    """Area between the gain curve and the random-targeting diagonal (trapezoid rule).
    Units: incremental outcomes per user. > 0 means better than random targeting.
    This is our Qini-style coefficient; Step 7 adds bootstrap CIs."""
    f = curve["fraction"].to_numpy()
    g = curve[col].to_numpy()
    random_line = f * g[-1]
    return float(np.trapezoid(g - random_line, f))


def uplift_at_k(
    y: np.ndarray, t: np.ndarray, score: np.ndarray, k: float, psi: np.ndarray | None = None, seed: int = 0,
) -> dict:
    """Average uplift (per targeted user) among the top-k fraction, with 95% CIs.
    Also returns the share of all incremental outcomes captured by targeting that fraction."""
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    idx = _order(score, seed)[: max(1, int(round(k * len(y))))]
    yt, tt = y[idx], t[idx]
    n1, n0 = tt.sum(), (1 - tt).sum()
    p1, p0 = (yt * tt).sum() / n1, (yt * (1 - tt)).sum() / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    out = {"k": k, "n": int(len(idx)), "naive": {"uplift": p1 - p0, "lo": p1 - p0 - Z95 * se, "hi": p1 - p0 + Z95 * se}}
    if psi is not None:
        ps = np.asarray(psi, float)
        top = ps[idx]
        se_dr = top.std(ddof=1) / np.sqrt(len(top))
        m = top.mean()
        out["dr"] = {"uplift": float(m), "lo": float(m - Z95 * se_dr), "hi": float(m + Z95 * se_dr),
                     "share_of_total_gain": float(top.sum() / ps.sum()) if ps.sum() != 0 else float("nan")}
    out["naive"] = {kk: float(v) for kk, v in out["naive"].items()}
    return out


def evaluate_scores(
    scores: dict[str, np.ndarray], y: np.ndarray, t: np.ndarray, psi: np.ndarray | None = None,
    ks: tuple[float, ...] = (0.1, 0.2, 0.3), seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Summary table (one row per score) and the curves, for several targeting scores."""
    rows, curves = [], {}
    for name, s in scores.items():
        c = uplift_curve(y, t, s, psi, seed=seed)
        curves[name] = c
        row = {"model": name, "area_naive": area_above_random(c, "gain_naive")}
        if psi is not None:
            row["area_dr"] = area_above_random(c, "gain_dr")
        for k in ks:
            r = uplift_at_k(y, t, s, k, psi, seed=seed)
            row[f"uplift@{int(k * 100)}_naive"] = r["naive"]["uplift"]
            if psi is not None:
                row[f"uplift@{int(k * 100)}_dr"] = r["dr"]["uplift"]
                row[f"uplift@{int(k * 100)}_dr_lo"] = r["dr"]["lo"]
                row[f"uplift@{int(k * 100)}_dr_hi"] = r["dr"]["hi"]
                row[f"gain_share@{int(k * 100)}_dr"] = r["dr"]["share_of_total_gain"]
        rows.append(row)
    return pd.DataFrame(rows), curves


def uplift_by_score_bins(score: np.ndarray, psi: np.ndarray, mu0: np.ndarray, n_bins: int = 20) -> pd.DataFrame:
    """Doubly robust uplift, baseline (no-treatment) rate and relative lift in equal-size bins
    of a score, highest scores first. Shows where 'likely to respond' and 'persuadable' part ways."""
    order = _order(score)
    bins = np.empty(len(score), dtype=int)
    bins[order] = np.arange(len(score)) * n_bins // len(score)  # 0 = top bin
    d = pd.DataFrame({"bin": bins, "score": score, "psi": psi, "mu0": mu0})
    g = d.groupby("bin").agg(score=("score", "mean"), baseline=("mu0", "mean"), uplift=("psi", "mean"),
                             se=("psi", lambda x: x.std(ddof=1) / np.sqrt(len(x))), n=("psi", "size"))
    g["lo"], g["hi"] = g["uplift"] - Z95 * g["se"], g["uplift"] + Z95 * g["se"]
    g["relative_lift"] = g["uplift"] / g["baseline"]
    g["top_pct"] = (g.index + 1) * 100 / n_bins
    return g.reset_index()


def bootstrap_uplift(
    scores: dict[str, np.ndarray], psi: np.ndarray, ks: tuple[float, ...] = (0.1, 0.2, 0.3),
    n_boot: int = 300, seed: int = 0, grid: int = 101,
) -> dict[str, dict[str, np.ndarray]]:
    """Paired Poisson bootstrap of doubly robust uplift metrics.

    Each replicate draws one Poisson(1) weight per user, shared by every model, so the
    replicates of different models are paired and their differences have honest CIs.
    Returns {model: {"area": (n_boot,), "uplift@10": (n_boot,), ...}}."""
    psi = np.asarray(psi, float)
    n = len(psi)
    orders = {m: _order(s, seed) for m, s in scores.items()}
    psi_sorted = {m: psi[o] for m, o in orders.items()}
    f_grid = np.linspace(0, 1, grid)
    rng = np.random.default_rng(seed)
    out = {m: {"area": np.empty(n_boot), **{f"uplift@{int(k * 100)}": np.empty(n_boot) for k in ks}} for m in scores}
    for b in range(n_boot):
        w = rng.poisson(1.0, n).astype(np.float32)
        W = w.sum()
        for m, o in orders.items():
            ws = w[o]
            cw = np.cumsum(ws, dtype=np.float64)
            cg = np.cumsum(ws * psi_sorted[m], dtype=np.float64)
            frac = cw / W
            idx = np.searchsorted(frac, f_grid[1:], side="left")
            idx = np.minimum(idx, n - 1)
            g = np.concatenate([[0.0], cg[idx] / W])
            out[m]["area"][b] = np.trapezoid(g - f_grid * g[-1], f_grid)
            for k in ks:
                i = min(int(np.searchsorted(frac, k, side="left")), n - 1)
                out[m][f"uplift@{int(k * 100)}"][b] = cg[i] / cw[i]
    return out


def summarize_bootstrap(boot: dict, baseline: str, level: float = 0.95) -> pd.DataFrame:
    """Percentile CIs for each model's metrics and for paired differences vs `baseline`."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for m, metrics in boot.items():
        for name, vals in metrics.items():
            d = vals - boot[baseline][name]
            rows.append({"model": m, "metric": name, "boot_mean": vals.mean(),
                         "lo": np.quantile(vals, lo_q), "hi": np.quantile(vals, hi_q),
                         "diff_vs_baseline": d.mean(), "diff_lo": np.quantile(d, lo_q), "diff_hi": np.quantile(d, hi_q),
                         "p_diff_le_0": float((d <= 0).mean())})
    return pd.DataFrame(rows)
