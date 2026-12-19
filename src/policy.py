"""Step 9: campaign policy optimisation under a budget.

Each targeting policy ranks users and contacts the top k% (or everyone whose predicted value
beats the contact cost). Its value is estimated with doubly robust pseudo-outcomes:
    phi_i = value_per_conversion * psi_conversion_i + value_per_visit * psi_visit_i
    net value of a targeted set S = sum_{i in S} (phi_i - cost_per_contact)
reported per 1 million eligible users. Paired Poisson bootstrap gives CIs for each policy and for
differences between policies.

Value score (the policy this step proposes): predicted incremental value per user
    v(x) = value_per_conversion * tau_conversion(x) + value_per_visit * tau_visit(x)
The learner behind it (S- or DR-learner) is chosen on VALIDATION; test is used only to report.

    python -m src.policy          # ~8 min
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.uplift_metrics import _order

SCALE = 1_000_000


def value_pseudo_outcome(dr: pd.DataFrame, decision: dict) -> np.ndarray:
    return (decision["value_per_conversion"] * dr["psi_conversion"].to_numpy()
            + decision["value_per_visit"] * dr["psi_visit"].to_numpy())


def value_score(tau_visit: np.ndarray, tau_conversion: np.ndarray, decision: dict) -> np.ndarray:
    return decision["value_per_conversion"] * np.asarray(tau_conversion) + decision["value_per_visit"] * np.asarray(tau_visit)


def net_value_curve(score: np.ndarray, phi: np.ndarray, cost: float, n_points: int = 201, seed: int = 0) -> pd.DataFrame:
    """Net value per 1M users when targeting the top fraction f by score, for f on a grid."""
    n = len(phi)
    o = _order(score, seed)
    c = np.concatenate([[0.0], np.cumsum(phi[o] - cost)])
    ks = np.unique(np.linspace(0, n, n_points).round().astype(int))
    return pd.DataFrame({"fraction": ks / n, "net_value": c[ks] / n * SCALE})


def best_budget(curve: pd.DataFrame) -> dict:
    i = int(curve["net_value"].idxmax())
    return {"fraction": float(curve.loc[i, "fraction"]), "net_value": float(curve.loc[i, "net_value"])}


def policy_summary(mask: np.ndarray, dr: pd.DataFrame, decision: dict) -> dict:
    """Point estimates for one targeted set, per 1M users."""
    n = len(mask)
    s = SCALE / n
    iv = dr["psi_visit"].to_numpy()[mask].sum() * s
    ic = dr["psi_conversion"].to_numpy()[mask].sum() * s
    contacts = mask.sum() * s
    gross = decision["value_per_visit"] * iv + decision["value_per_conversion"] * ic
    cost = contacts * decision["cost_per_contact"]
    return {"share_targeted": float(mask.mean()), "contacts": float(contacts), "incremental_visits": float(iv),
            "incremental_conversions": float(ic), "gross_value": float(gross), "cost": float(cost),
            "net_value": float(gross - cost), "roi": float((gross - cost) / cost) if cost > 0 else None,
            "cost_per_incremental_conversion": float(cost / ic) if ic > 0 else None}


def top_k_mask(score: np.ndarray, k: float, seed: int = 0) -> np.ndarray:
    m = np.zeros(len(score), bool)
    m[_order(score, seed)[: int(round(k * len(score)))]] = True
    return m


def bootstrap_policies(masks: dict[str, np.ndarray], phi: np.ndarray, cost: float, n_boot: int = 300,
                       seed: int = 0) -> dict[str, np.ndarray]:
    """Paired Poisson bootstrap of net value per 1M users for fixed targeted sets."""
    rng = np.random.default_rng(seed)
    n = len(phi)
    out = {k: np.empty(n_boot) for k in masks}
    net = (phi - cost).astype(np.float64)
    for b in range(n_boot):
        w = rng.poisson(1.0, n).astype(np.float64)
        W = w.sum()
        wn = w * net
        for k, m in masks.items():
            out[k][b] = wn[m].sum() / W * SCALE
    return out


def sensitivity(score: np.ndarray, dr: pd.DataFrame, values_conv=(25, 50, 100), costs=(0.02, 0.05, 0.10),
                value_per_visit: float = 1.0, tau: tuple[np.ndarray, np.ndarray] | None = None) -> pd.DataFrame:
    """For each (value per conversion, cost) scenario: best budget and net value of the value-score
    policy (re-scored for the scenario if tau=(tau_visit, tau_conv) is given) vs targeting everyone."""
    rows = []
    for vc in values_conv:
        for c in costs:
            dec = {"value_per_conversion": vc, "value_per_visit": value_per_visit, "cost_per_contact": c}
            phi = value_pseudo_outcome(dr, dec)
            s = value_score(tau[0], tau[1], dec) if tau is not None else score
            bb = best_budget(net_value_curve(s, phi, c))
            everyone = float((phi - c).mean() * SCALE)
            rows.append({"value_per_conversion": vc, "cost_per_contact": c, "best_fraction": bb["fraction"],
                         "best_net_value": bb["net_value"], "target_everyone_net_value": everyone,
                         "break_even_rule_fraction": float((s > c).mean())})
    return pd.DataFrame(rows)


def predict_taus(models_dir, X: pd.DataFrame, learner: str) -> tuple[np.ndarray, np.ndarray]:
    import joblib

    tv = joblib.load(models_dir / f"uplift_{learner}_visit.joblib").predict(X)
    tc = joblib.load(models_dir / f"uplift_{learner}_conversion.joblib").predict(X)
    return tv, tc


def plot_curves(curves: dict, best: dict, labels: dict, colors: dict, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, c in curves.items():
        ax.plot(c["fraction"] * 100, c["net_value"] / 1000, color=colors[k], lw=2.2 if k == "value_score" else 1.6,
                ls="--" if k.startswith("response") else "-", label=labels[k])
        if k in best and k != "random":
            ax.plot(best[k]["fraction"] * 100, best[k]["net_value"] / 1000, "o", color=colors[k], ms=6)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("users targeted (%)")
    ax.set_ylabel("net value per 1M users (thousands)")
    ax.set_title("Net value by budget (test, doubly robust; dots = best budget)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(sens: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, title, fmt in ((axes[0], "best_fraction", "Best share of users to target", "{:.0%}"),
                                (axes[1], "gain_vs_everyone", "Net value gain vs targeting everyone (per 1M users)", "{:,.0f}")):
        piv = sens.pivot(index="value_per_conversion", columns="cost_per_contact", values=col)
        im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                        color="white" if v > np.nanmean(piv.values) else "#191919")
        ax.set_xticks(range(piv.shape[1]), [f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"{v:g}" for v in piv.index])
        ax.set_xlabel("cost per contact")
        ax.set_ylabel("value per conversion")
        ax.set_title(title)
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.datasets import load_split, model_inputs
    from src.nuisance import load_dr

    cfg = load_config()
    dec, md, rd = cfg["decision"], cfg["paths"]["models_dir"], cfg["paths"]["reports_dir"]
    ks = tuple(dec["budget_fractions"])
    cost = dec["cost_per_contact"]
    n_boot = int(argv[argv.index("--boot") + 1]) if "--boot" in argv else 300

    # 1. Choose the learner behind the value score on VALIDATION
    valid, dr_v = load_split("valid"), load_dr("valid")
    Xv, _, _ = model_inputs(valid, "visit")
    phi_v = value_pseudo_outcome(dr_v, dec)
    choice = {}
    for learner in ("s_learner", "dr_learner"):
        tv, tc = predict_taus(md, Xv, learner)
        choice[learner] = best_budget(net_value_curve(value_score(tv, tc, dec), phi_v, cost))
        print(f"validation: value score from {learner}: best net {choice[learner]['net_value']:,.0f} "
              f"at {choice[learner]['fraction']:.0%}", flush=True)
    learner = max(choice, key=lambda k: choice[k]["net_value"])
    print(f"-> value score uses the {learner}", flush=True)
    del valid, dr_v, Xv

    # 2. Report on TEST
    test, dr = load_split("test"), load_dr("test")
    assert (dr["row_id"].to_numpy() == test["row_id"].to_numpy()).all()
    X, _, _ = model_inputs(test, "visit")
    sc = pd.read_parquet(cfg["paths"]["processed_dir"] / "test_scores.parquet")
    assert (sc["row_id"].to_numpy() == test["row_id"].to_numpy()).all()
    tv, tc = predict_taus(md, X, learner)
    phi = value_pseudo_outcome(dr, dec)
    rng = np.random.default_rng(cfg["split"]["random_seed"])
    scores = {"random": rng.random(len(test)), "response_visit": sc["response_visit"].to_numpy(),
              "response_conversion": sc["response_conversion"].to_numpy(),
              "visit_uplift": sc["s_learner_visit"].to_numpy(), "value_score": value_score(tv, tc, dec)}
    labels = {"random": "random", "response_visit": "response model (visit)", "response_conversion": "response model (conversion)",
              "visit_uplift": "visit uplift (S-learner)", "value_score": f"value score ({learner})"}
    colors = {"random": "#9c9c9c", "response_visit": "#666666", "response_conversion": "#191919",
              "visit_uplift": "#257de0", "value_score": "#00b894"}

    curves = {k: net_value_curve(s, phi, cost) for k, s in scores.items()}
    best = {k: best_budget(c) for k, c in curves.items()}
    masks = {"everyone": np.ones(len(test), bool)}
    for k, s in scores.items():
        for f in ks:
            masks[f"{k}@{int(f * 100)}"] = top_k_mask(s, f)
    masks["value_score@break_even"] = scores["value_score"] > cost          # contact if predicted value > cost
    masks["value_score@1.5x_cost"] = scores["value_score"] > 1.5 * cost     # conservative minimum-value rule
    summary = {k: policy_summary(m, dr, dec) for k, m in masks.items()}

    print(f"bootstrapping net value x{n_boot} ...", flush=True)
    boot = bootstrap_policies(masks, phi, cost, n_boot, seed=cfg["split"]["random_seed"])
    base = "response_conversion"
    for k in masks:
        b = boot[k]
        summary[k]["net_value_ci"] = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
        ref = f"{base}@{k.split('@')[1]}" if "@" in k and f"{base}@{k.split('@')[1]}" in boot else None
        if ref and ref != k:
            d = b - boot[ref]
            summary[k]["diff_vs_response_conversion"] = [float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]

    # Calibration of the value score's level: predicted vs measured total value in the targeted top 20%
    m20 = masks["value_score@20"]
    level = {"predicted_net_top20": float((scores["value_score"][m20] - cost).sum() / len(test) * SCALE),
             "measured_net_top20": summary["value_score@20"]["net_value"]}

    sens = sensitivity(scores["value_score"], dr, tau=(tv, tc))
    sens["gain_vs_everyone"] = sens["best_net_value"] - sens["target_everyone_net_value"]

    # Console
    print(f"\n=== TEST policy comparison (per 1M users; scenario: {dec['value_per_conversion']}/conv, "
          f"{dec['value_per_visit']}/visit, {cost}/contact) ===")
    print(f"  {'policy':<32}{'targeted':>9}{'incr conv':>10}{'incr visits':>12}{'net value':>11}{'95% CI':>22}{'vs resp-conv':>26}")
    for k, r in summary.items():
        d = r.get("diff_vs_response_conversion")
        dtxt = f"{d[0]:+,.0f} ({d[1]:+,.0f},{d[2]:+,.0f})" if d else ""
        print(f"  {k:<32}{r['share_targeted']:>9.1%}{r['incremental_conversions']:>10,.0f}{r['incremental_visits']:>12,.0f}"
              f"{r['net_value']:>11,.0f}  ({r['net_value_ci'][0]:>8,.0f},{r['net_value_ci'][1]:>8,.0f}){dtxt:>26}")
    print("\nbest budget per ranking: " + "; ".join(f"{k} {v['fraction']:.0%} -> {v['net_value']:,.0f}" for k, v in best.items()))
    print(f"value-score level check (top 20%): predicted net {level['predicted_net_top20']:,.0f} vs measured {level['measured_net_top20']:,.0f}")
    print("\nsensitivity (value score):")
    print(sens.round(3).to_string(index=False))

    res = {"assumptions": {k: dec[k] for k in ("value_per_conversion", "value_per_visit", "cost_per_contact")},
           "value_score_learner": learner, "validation_choice": choice, "policies": summary, "best_budget": best,
           "value_score_level_check": level, "sensitivity": sens.to_dict(orient="records"), "n_boot": n_boot}
    (rd / "metrics" / "policy.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    plot_curves(curves, best, labels, colors, rd / "figures" / "20_policy_net_value.png")
    plot_sensitivity(sens, rd / "figures" / "21_policy_sensitivity.png")
    print(f"\nreport -> {rd / 'metrics' / 'policy.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
