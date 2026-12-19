import numpy as np
import pandas as pd
import pytest

from src.uplift_metrics import area_above_random, evaluate_scores, uplift_at_k, uplift_curve


def _data(n=200_000, seed=0):
    """Uplift 0.06 for x > 0.7, 0 elsewhere; baseline visit rate is HIGH where uplift is zero
    for x < 0.2 ("sure things"), so a response score and an uplift score disagree."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < 0.85).astype(int)
    tau = np.where(x > 0.7, 0.06, 0.0)
    base = np.where(x < 0.2, 0.30, 0.03)
    y = (rng.random(n) < base + t * tau).astype(int)
    psi = np.where(t == 1, y / 0.85, -y / 0.15) - (np.where(t == 1, base, base) * 0)  # IPW pseudo-outcome
    return x, t, y, tau, base, psi.astype(float)


def test_curve_ends_at_ate_and_starts_at_zero():
    x, t, y, tau, _, psi = _data()
    c = uplift_curve(y, t, x, psi)
    assert c["fraction"].iloc[0] == 0 and c["gain_naive"].iloc[0] == 0 and c["gain_dr"].iloc[0] == 0
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert c["gain_naive"].iloc[-1] == pytest.approx(ate)
    assert c["gain_dr"].iloc[-1] == pytest.approx(psi.mean())


def test_true_uplift_score_beats_response_and_random():
    x, t, y, tau, base, psi = _data()
    rng = np.random.default_rng(1)
    table, _ = evaluate_scores({"uplift": tau + rng.normal(0, 1e-3, len(x)), "response": base + 0.06 * tau,
                                "random": rng.random(len(x))}, y, t, psi)
    a = table.set_index("model")["area_dr"]
    assert a["uplift"] > a["response"] and a["uplift"] > 0.005
    assert abs(a["random"]) < 0.003


def test_uplift_at_k_recovers_segment_effect():
    x, t, y, tau, _, psi = _data()
    r = uplift_at_k(y, t, x, 0.3, psi)
    assert r["n"] == 60_000
    assert r["naive"]["uplift"] == pytest.approx(0.06, abs=0.01)
    assert r["dr"]["lo"] < 0.06 < r["dr"]["hi"]
    assert r["dr"]["share_of_total_gain"] == pytest.approx(1.0, abs=0.25)


def test_area_of_diagonal_is_zero():
    c = pd.DataFrame({"fraction": np.linspace(0, 1, 11), "g": np.linspace(0, 0.01, 11)})
    assert area_above_random(c, "g") == pytest.approx(0.0, abs=1e-12)


def test_ties_do_not_follow_row_order():
    # all scores equal: the curve should look like random targeting even if outcomes are sorted
    n = 50_000
    t = np.tile([1] * 17 + [0] * 3, n // 20)
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    c = uplift_curve(y, t, np.zeros(n))
    assert abs(area_above_random(c, "gain_naive")) < 0.01


def test_uplift_by_score_bins_orders_top_first():
    from src.uplift_metrics import uplift_by_score_bins
    x, t, y, tau, base, psi = _data(n=40_000)
    b = uplift_by_score_bins(x, psi, base, n_bins=10)
    assert len(b) == 10 and b["n"].sum() == 40_000
    assert b.loc[0, "score"] > b.loc[9, "score"]
    assert b.loc[0, "uplift"] > b.loc[9, "uplift"]  # top decile (x > 0.9) has the uplift


def test_bootstrap_paired_differences():
    from src.uplift_metrics import bootstrap_uplift, summarize_bootstrap
    x, t, y, tau, base, psi = _data(n=60_000)
    rng = np.random.default_rng(3)
    scores = {"good": tau + rng.normal(0, 1e-3, len(x)), "random": rng.random(len(x))}
    boot = bootstrap_uplift(scores, psi, ks=(0.3,), n_boot=40, seed=1)
    assert boot["good"]["area"].shape == (40,)
    s = summarize_bootstrap(boot, "random").set_index(["model", "metric"])
    assert s.loc[("good", "uplift@30"), "diff_lo"] > 0          # clearly better than random
    assert s.loc[("random", "area"), "diff_vs_baseline"] == 0   # baseline vs itself
    point = uplift_at_k(y, t, scores["good"], 0.3, psi)["dr"]["uplift"]
    assert s.loc[("good", "uplift@30"), "boot_mean"] == pytest.approx(point, abs=0.01)
