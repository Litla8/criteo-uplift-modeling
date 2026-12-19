import numpy as np
import pandas as pd
import pytest

from src import simulator as sim
from src.uplift_metrics import _order


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 20_000
    tv = rng.normal(0.01, 0.01, n)
    tc = rng.normal(0.001, 0.001, n)
    scores = pd.DataFrame({"response_visit": rng.random(n), "response_conversion": rng.random(n),
                           "s_learner_visit": tv + rng.normal(0, 0.005, n), "dr_learner_visit": tv, "dr_learner_conversion": tc})
    dr = pd.DataFrame({"psi_visit": tv + rng.normal(0, 0.5, n), "psi_conversion": tc + rng.normal(0, 0.05, n)})
    return scores, dr


def test_aggregates_shape_and_totals(data):
    scores, dr = data
    agg = sim.build_aggregates(scores, dr, n_bins=100)
    assert set(sim.FIXED_RANKINGS) <= set(agg["ranking"])
    assert set(sim.value_ranking_keys()) <= set(agg["ranking"])
    for _, g in agg.groupby("ranking"):
        assert len(g) == 100 and g["n"].sum() == len(dr)
        assert g["s_v"].sum() == pytest.approx(dr["psi_visit"].sum())


def test_curve_matches_direct_computation(data):
    scores, dr = data
    agg = sim.build_aggregates(scores, dr, n_bins=100)
    vc, vv, cost = 50, 1.0, 0.05
    c = sim.curve(agg, "value", vc, vv, cost)
    score = scores["dr_learner_conversion"] + scores["dr_learner_visit"] / 50
    o = _order(score.to_numpy(), 0)
    k = len(o) // 10
    phi = vc * dr["psi_conversion"].to_numpy() + vv * dr["psi_visit"].to_numpy()
    direct = (phi[o[:k]] - cost).sum() / len(o) * sim.SCALE
    row = sim.at_fraction(c, 0.10)
    assert row["net_value"] == pytest.approx(direct, rel=1e-9)
    se = np.sqrt(((phi[o[:k]] - cost) ** 2).sum()) / len(o) * sim.SCALE
    assert row["net_value_hi"] - row["net_value"] == pytest.approx(1.96 * se, rel=1e-6)
    assert sim.at_fraction(c, 0)["net_value"] == 0


def test_ratio_keys():
    assert sim.ratio_key(50, 1) == "value_50"
    assert sim.ratio_key(25, 0.5) == "value_50"
    assert sim.ratio_key(50, 0) == "value_inf"


def test_break_even_and_cap(data):
    scores, dr = data
    agg = sim.build_aggregates(scores, dr, n_bins=100)
    lo_cost = sim.break_even_fraction(agg, 50, 1, 0.01)
    hi_cost = sim.break_even_fraction(agg, 50, 1, 0.10)
    assert 0 <= hi_cost <= lo_cost <= 1
    rec = sim.recommend(agg, 50, 1, 0.01, max_share=0.05)
    assert rec["recommended_share"] <= 0.05 + 1e-9
    assert rec["capped"] == (rec["rule_share"] > 0.05)
    assert rec["gain_vs_everyone"] == pytest.approx(rec["policy"]["net_value"] - rec["contact_everyone"]["net_value"])


def test_unknown_ratio_raises(data):
    scores, dr = data
    agg = sim.build_aggregates(scores, dr, n_bins=10)
    with pytest.raises(KeyError):
        sim.curve(agg, "value", 33, 1, 0.05)
