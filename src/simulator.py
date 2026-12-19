"""Campaign simulator maths, shared by the Streamlit app and the API.

The full test set (4.19M users) is too big to ship with an app, but every policy question in
the simulator ("contact the top k% by ranking R, given these prices, what is it worth?") only
needs sums over users in rank order. So `build_aggregates` sorts the test users by each ranking,
cuts them into 1,000 equal bins (0.1% of users each) and stores per-bin sums of the doubly
robust pseudo-outcomes. Any price scenario and budget is then exact at 0.1% resolution:

    net value of top bins S = sum_S (v_conv * psi_conv + v_visit * psi_visit) - cost * n_S

Confidence intervals use the closed-form variance of the Poisson bootstrap used in Steps 7-9:
Var(sum_S w_i x_i) = sum_S x_i^2 with x_i = phi_i - cost, so the per-bin sums of squares and the
cross-product of the two pseudo-outcomes are stored too.

Rankings
  random, response_visit, response_conversion, visit_uplift (S-learner)
  value_<r>: DR-learner value score  v_conv * tau_conv + v_visit * tau_visit, which ranks users
             by tau_conv + tau_visit / r with r = v_conv / v_visit. One ranking per price ratio
             on the simulator's grid (r = inf when visits are worth nothing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.uplift_metrics import _order

SCALE = 1_000_000
N_BINS = 1000
VALUE_PER_CONVERSION_GRID = [10, 25, 50, 75, 100, 150, 200]
VALUE_PER_VISIT_GRID = [0.0, 0.5, 1.0, 2.0]
FIXED_RANKINGS = ["random", "response_visit", "response_conversion", "visit_uplift"]
RANKING_LABELS = {"random": "Random", "response_visit": "Response model (visit)",
                  "response_conversion": "Response model (conversion)", "visit_uplift": "Visit uplift (S-learner)",
                  "value": "Value score (DR-learner)"}
AGG_COLUMNS = ["n", "s_v", "s_c", "s_vv", "s_cc", "s_vc", "tau_v", "tau_c"]


def ratio_key(value_per_conversion: float, value_per_visit: float) -> str:
    if value_per_visit <= 0:
        return "value_inf"
    r = value_per_conversion / value_per_visit
    return f"value_{r:g}"


def value_ranking_keys() -> list[str]:
    return sorted({ratio_key(c, v) for c in VALUE_PER_CONVERSION_GRID for v in VALUE_PER_VISIT_GRID})


def _value_rank_score(tau_v: np.ndarray, tau_c: np.ndarray, key: str) -> np.ndarray:
    r = key.split("_", 1)[1]
    return tau_c if r == "inf" else tau_c + tau_v / float(r)


def _bin_sums(order: np.ndarray, cols: dict[str, np.ndarray], n_bins: int) -> pd.DataFrame:
    n = len(order)
    edges = np.linspace(0, n, n_bins + 1).round().astype(int)
    out = {"bin": np.arange(n_bins), "n": np.diff(edges).astype(float)}
    for name, x in cols.items():
        c = np.concatenate([[0.0], np.cumsum(x[order], dtype=np.float64)])
        out[name] = c[edges[1:]] - c[edges[:-1]]
    return pd.DataFrame(out)


def build_aggregates(scores: pd.DataFrame, dr: pd.DataFrame, n_bins: int = N_BINS, seed: int = 0) -> pd.DataFrame:
    """Per-ranking, per-bin sums. `scores` needs response_visit, response_conversion, s_learner_visit,
    dr_learner_visit, dr_learner_conversion; `dr` needs psi_visit, psi_conversion (same row order)."""
    pv = dr["psi_visit"].to_numpy(np.float64)
    pc = dr["psi_conversion"].to_numpy(np.float64)
    tv = scores["dr_learner_visit"].to_numpy(np.float64)
    tc = scores["dr_learner_conversion"].to_numpy(np.float64)
    cols = {"s_v": pv, "s_c": pc, "s_vv": pv * pv, "s_cc": pc * pc, "s_vc": pv * pc, "tau_v": tv, "tau_c": tc}
    rank_scores = {"random": np.random.default_rng(seed).random(len(pv)),
                   "response_visit": scores["response_visit"].to_numpy(),
                   "response_conversion": scores["response_conversion"].to_numpy(),
                   "visit_uplift": scores["s_learner_visit"].to_numpy()}
    for k in value_ranking_keys():
        rank_scores[k] = _value_rank_score(tv, tc, k)
    parts = []
    for name, s in rank_scores.items():
        b = _bin_sums(_order(s, seed), cols, n_bins)
        b["tau_v"] /= b["n"]          # store bin means of the predicted uplifts
        b["tau_c"] /= b["n"]
        b.insert(0, "ranking", name)
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def ranking_key(ranking: str, value_per_conversion: float, value_per_visit: float) -> str:
    return ratio_key(value_per_conversion, value_per_visit) if ranking == "value" else ranking


def curve(agg: pd.DataFrame, ranking: str, value_per_conversion: float, value_per_visit: float,
          cost: float) -> pd.DataFrame:
    """Cumulative policy value when contacting the top 0, 1, ..., N_BINS bins, per 1M users."""
    key = ranking_key(ranking, value_per_conversion, value_per_visit)
    a = agg[agg["ranking"] == key].sort_values("bin")
    if a.empty:
        raise KeyError(f"ranking {key} not in aggregates (prices off the simulator grid?)")
    vc, vv = value_per_conversion, value_per_visit
    n_total = a["n"].sum()
    cn = np.concatenate([[0.0], a["n"].cumsum()])
    cv = np.concatenate([[0.0], a["s_v"].cumsum()])
    cc = np.concatenate([[0.0], a["s_c"].cumsum()])
    gross = vc * cc + vv * cv
    net = gross - cost * cn
    # Poisson-bootstrap variance of sum (phi - cost) over the targeted users
    s_phi2 = np.concatenate([[0.0], (vc * vc * a["s_cc"] + vv * vv * a["s_vv"] + 2 * vc * vv * a["s_vc"]).cumsum()])
    var = s_phi2 - 2 * cost * gross + cost * cost * cn
    se = np.sqrt(np.clip(var, 0, None))
    k = SCALE / n_total
    return pd.DataFrame({"fraction": cn / n_total, "contacts": cn * k, "incremental_visits": cv * k,
                         "incremental_conversions": cc * k, "gross_value": gross * k, "cost": cost * cn * k,
                         "net_value": net * k, "net_value_lo": (net - 1.96 * se) * k, "net_value_hi": (net + 1.96 * se) * k})


def at_fraction(c: pd.DataFrame, fraction: float) -> dict:
    i = int(np.abs(c["fraction"].to_numpy() - fraction).argmin())
    row = c.iloc[i].to_dict()
    row["roi"] = row["net_value"] / row["cost"] if row["cost"] > 0 else None
    row["cost_per_incremental_conversion"] = row["cost"] / row["incremental_conversions"] if row["incremental_conversions"] > 0 else None
    return {k: (float(v) if v is not None else None) for k, v in row.items()}


def best(c: pd.DataFrame) -> dict:
    return at_fraction(c, float(c.loc[c["net_value"].idxmax(), "fraction"]))


def break_even_fraction(agg: pd.DataFrame, value_per_conversion: float, value_per_visit: float, cost: float,
                        threshold_multiple: float = 1.0) -> float:
    """Share of users whose predicted value (bin mean of the DR-learner value score) beats
    threshold_multiple * cost: the self-sizing rule from Step 9."""
    a = agg[agg["ranking"] == ratio_key(value_per_conversion, value_per_visit)].sort_values("bin")
    pred = value_per_conversion * a["tau_c"].to_numpy() + value_per_visit * a["tau_v"].to_numpy()
    above = pred > threshold_multiple * cost
    k = int(np.argmin(above)) if not above.all() else len(above)   # first bin that falls below the bar
    return float(a["n"].to_numpy()[:k].sum() / a["n"].sum())


def recommend(agg: pd.DataFrame, value_per_conversion: float, value_per_visit: float, cost: float,
              max_share: float = 0.20) -> dict:
    """Step 9 recommendation: value-score break-even rule, capped at max_share of users."""
    c = curve(agg, "value", value_per_conversion, value_per_visit, cost)
    rule = break_even_fraction(agg, value_per_conversion, value_per_visit, cost)
    share = min(rule, max_share)
    everyone = at_fraction(c, 1.0)
    out = at_fraction(c, share)
    return {"rule_share": rule, "capped": rule > max_share, "recommended_share": out["fraction"],
            "policy": out, "best_in_hindsight": best(c), "contact_everyone": everyone,
            "gain_vs_everyone": out["net_value"] - everyone["net_value"]}
