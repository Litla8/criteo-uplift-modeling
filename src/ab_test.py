"""Step 10: A/B test design and analysis for rolling out the targeting policy.

Design (docs/10_ab_test_plan.md): users are randomised into
  A  current practice (incumbent policy),
  B  new policy (value-score break-even rule, capped at 20% of users),
  H  small no-ads holdout (measures absolute incremental value of each arm).
Primary metric: net value per user = v_conv * conversion + v_visit * visit - cost * contacted.
Because untargeted users in both arms see no ads, the difference in mean net value per user
between A and B is an unbiased estimate of the difference in policy value; no uplift model is
needed to read the test.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def sample_size_mean_diff(sd: float, delta: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0) -> dict:
    """Users per arm to detect a difference `delta` in a mean with per-user standard deviation `sd`
    (two-sided z-test). ratio = n_B / n_A."""
    if delta <= 0 or sd <= 0:
        raise ValueError("delta and sd must be positive")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    n_a = math.ceil((1 + 1 / ratio) * (z * sd / delta) ** 2)
    return {"n_a": n_a, "n_b": math.ceil(n_a * ratio), "total": n_a + math.ceil(n_a * ratio)}


def minimum_detectable_effect(sd: float, n_a: int, n_b: int, alpha: float = 0.05, power: float = 0.8) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * math.sqrt(1 / n_a + 1 / n_b))


def sample_size_proportions(p_a: float, p_b: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm for a difference in two proportions (guardrail metrics)."""
    sd = math.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / 2)
    return sample_size_mean_diff(sd, abs(p_b - p_a), alpha, power)["n_a"]


def net_value_per_user(df: pd.DataFrame, value_per_conversion: float, value_per_visit: float, cost: float) -> np.ndarray:
    return (value_per_conversion * df["conversion"].to_numpy(float) + value_per_visit * df["visit"].to_numpy(float)
            - cost * df["contacted"].to_numpy(float))


def srm_test(n_observed: dict, expected_share: dict) -> dict:
    arms = list(n_observed)
    obs = np.array([n_observed[a] for a in arms], float)
    exp = np.array([expected_share[a] for a in arms], float)
    exp = exp / exp.sum() * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return {"chi2": float(chi2), "p_value": float(p), "ok": bool(p >= 0.001)}


def analyze(df: pd.DataFrame, value_per_conversion: float, value_per_visit: float, cost: float,
            expected_share: dict | None = None, alpha: float = 0.05) -> dict:
    """df: one row per user with arm (A/B/H), contacted, visit, conversion.
    Returns arm means, B - A difference with CI (Welch), each arm's lift over the holdout, SRM check."""
    y = net_value_per_user(df, value_per_conversion, value_per_visit, cost)
    g = pd.DataFrame({"arm": df["arm"].to_numpy(), "y": y, "visit": df["visit"], "conversion": df["conversion"],
                      "contacted": df["contacted"]})
    arms = g.groupby("arm").agg(n=("y", "size"), net_value=("y", "mean"), sd=("y", "std"), visit=("visit", "mean"),
                                conversion=("conversion", "mean"), contacted=("contacted", "mean"))
    z = stats.norm.ppf(1 - alpha / 2)

    def diff(a, b):
        d = arms.loc[b, "net_value"] - arms.loc[a, "net_value"]
        se = math.sqrt(arms.loc[a, "sd"] ** 2 / arms.loc[a, "n"] + arms.loc[b, "sd"] ** 2 / arms.loc[b, "n"])
        return {"diff": float(d), "lo": float(d - z * se), "hi": float(d + z * se),
                "p_value": float(2 * stats.norm.sf(abs(d) / se)) if se > 0 else None}

    out = {"arms": arms.reset_index().to_dict(orient="records"), "b_minus_a": diff("A", "B")}
    if "H" in arms.index:
        out["a_minus_holdout"] = diff("H", "A")
        out["b_minus_holdout"] = diff("H", "B")
    if expected_share:
        out["srm"] = srm_test(arms["n"].to_dict(), expected_share)
    return out


def simulate_test(n_per_arm: int, arm_effects: dict, base_visit: float = 0.038, base_conversion: float = 0.002,
                  contact_share: dict | None = None, seed: int = 0) -> pd.DataFrame:
    """Synthetic A/B/H data for tests and the app's demo: arm_effects = {arm: (visit lift, conversion lift)}
    applied to contacted users."""
    rng = np.random.default_rng(seed)
    contact_share = contact_share or {a: 0.15 for a in arm_effects}
    parts = []
    for arm, (dv, dc) in arm_effects.items():
        c = rng.random(n_per_arm) < contact_share.get(arm, 0.0)
        v = rng.random(n_per_arm) < base_visit + dv * c
        conv = v & (rng.random(n_per_arm) < (base_conversion + dc * c) / (base_visit + dv * c))
        parts.append(pd.DataFrame({"arm": arm, "contacted": c.astype(int), "visit": v.astype(int), "conversion": conv.astype(int)}))
    return pd.concat(parts, ignore_index=True)
