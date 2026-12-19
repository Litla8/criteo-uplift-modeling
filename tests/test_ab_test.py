import pytest

from src import ab_test as ab


def test_sample_size_textbook():
    # sd 1, delta 0.1, alpha .05, power .8 -> 2 * 7.849 / 0.01 = 1570 per arm
    assert ab.sample_size_mean_diff(1.0, 0.1)["n_a"] == pytest.approx(1570, abs=1)


def test_mde_inverts_sample_size():
    n = ab.sample_size_mean_diff(2.8, 0.03)["n_a"]
    assert ab.minimum_detectable_effect(2.8, n, n) == pytest.approx(0.03, rel=0.01)


def test_proportions():
    n = ab.sample_size_proportions(0.038, 0.048)
    assert 5_000 < n < 8_000


def test_analyze_detects_effect_and_srm():
    df = ab.simulate_test(60_000, {"A": (0.0, 0.0), "B": (0.05, 0.005), "H": (0.0, 0.0)},
                          contact_share={"A": 0.15, "B": 0.15, "H": 0.0}, seed=1)
    res = ab.analyze(df, 50, 1, 0.05, expected_share={"A": 1, "B": 1, "H": 1})
    assert res["b_minus_a"]["lo"] > 0
    assert res["srm"]["ok"]
    assert "b_minus_holdout" in res
    bad = ab.srm_test({"A": 10_000, "B": 11_000}, {"A": 1, "B": 1})
    assert not bad["ok"]


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ab.sample_size_mean_diff(1.0, 0.0)
