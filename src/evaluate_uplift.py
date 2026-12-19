"""Step 7: final, pre-registered evaluation of the targeting models on the TEST split.

Pre-registration: docs/07_uplift_evaluation.md. Primary: S-learner and DR-learner vs the
response model on visit uplift (area above random, uplift@10/20/30%), doubly robust, paired
Poisson bootstrap. Everything else is secondary.

    python -m src.evaluate_uplift              # ~10 min (scoring + 300 bootstrap replicates x 2 outcomes)
    python -m src.evaluate_uplift --boot 100   # faster, wider CI estimates
Writes reports/metrics/test_evaluation.json, data/processed/test_scores.parquet and figures 16-17.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.datasets import load_split, model_inputs
from src.train_baselines import policy_value
from src.train_uplift import COLORS, LABELS, MODEL_ORDER
from src.uplift_metrics import bootstrap_uplift, evaluate_scores, summarize_bootstrap

OUTCOMES = ("visit", "conversion")
PRIMARY = {"outcome": "visit", "candidates": ["s_learner", "dr_learner"], "baseline": "response"}


def score_test(test: pd.DataFrame, models_dir, seed: int = 42) -> dict[str, dict[str, np.ndarray]]:
    import joblib

    X, _, _ = model_inputs(test, "visit")
    rng = np.random.default_rng(seed)
    rand = rng.random(len(test))
    scores = {}
    for o in OUTCOMES:
        s = {"random": rand, "response": joblib.load(models_dir / f"response_treated_{o}.joblib").predict_proba(X)[:, 1]}
        for m in ("s_learner", "t_learner", "x_learner", "dr_learner"):
            s[m] = joblib.load(models_dir / f"uplift_{m}_{o}.joblib").predict(X)
        scores[o] = s
    return scores


def verdict(summary: pd.DataFrame, candidates, ks) -> list[dict]:
    """Apply the pre-registered rule: CI of the paired difference entirely above zero."""
    out = []
    s = summary.set_index(["model", "metric"])
    for m in candidates:
        for metric in ["area"] + [f"uplift@{int(k * 100)}" for k in ks]:
            r = s.loc[(m, metric)]
            out.append({"model": m, "metric": metric, "diff": float(r["diff_vs_baseline"]),
                        "lo": float(r["diff_lo"]), "hi": float(r["diff_hi"]),
                        "beats_baseline": bool(r["diff_lo"] > 0), "worse_than_baseline": bool(r["diff_hi"] < 0)})
    return out


def plot_test_curves(curves: dict, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, o in enumerate(OUTCOMES):
        for row, (gcol, title) in enumerate((("gain_dr", "doubly robust (primary)"), ("gain_naive", "standard Qini-style (unweighted)"))):
            ax = axes[row, col]
            for m in MODEL_ORDER:
                c = curves[o][m]
                ax.plot(c["fraction"] * 100, c[gcol] * 100, color=COLORS[m], lw=2.2 if m != "response" else 1.6,
                        ls="--" if m == "response" else "-", label=LABELS[m])
            for k in (10, 20, 30):
                ax.axvline(k, color="#e7e7e7", lw=1, zorder=0)
            ax.set_xlim(0, 100)
            ax.set_title(f"{o}: {title}")
            ax.set_xlabel("users targeted, ranked by score (%)")
            ax.set_ylabel(f"incremental {o}s per 100 users")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Test set (4.19M users): uplift curves", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_differences(summaries: dict, path, ks) -> None:
    """Forest plot: paired difference vs the response model, with 95% bootstrap CIs."""
    import matplotlib.pyplot as plt

    metrics = [f"uplift@{int(k * 100)}" for k in ks] + ["area"]
    models = ["s_learner", "dr_learner", "x_learner", "t_learner"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, o in zip(axes, OUTCOMES):
        s = summaries[o].set_index(["model", "metric"])
        yticks, ylabels = [], []
        y = 0
        for metric in metrics:
            for m in models:
                r = s.loc[(m, metric)]
                ax.errorbar(r["diff_vs_baseline"] * 100, y, xerr=[[(r["diff_vs_baseline"] - r["diff_lo"]) * 100],
                            [(r["diff_hi"] - r["diff_vs_baseline"]) * 100]], fmt="o", color=COLORS[m], ms=5, capsize=3, lw=1.6)
                yticks.append(y)
                ylabels.append(f"{metric} · {LABELS[m]}")
                y -= 1
            y -= 0.6
        ax.axvline(0, color="#666666", lw=1)
        ax.set_yticks(yticks, ylabels if ax is axes[0] else [""] * len(yticks), fontsize=8)
        ax.set_xlabel("difference vs response model (pts; area in pts x fraction)")
        ax.set_title(f"{o}: minus response model (95% paired CI)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.nuisance import load_dr

    cfg = load_config()
    n_boot = int(argv[argv.index("--boot") + 1]) if "--boot" in argv else 300
    ks = tuple(cfg["decision"]["budget_fractions"])
    seed = cfg["split"]["random_seed"]
    test, dr = load_split("test"), load_dr("test")
    assert (dr["row_id"].to_numpy() == test["row_id"].to_numpy()).all()
    print(f"test {len(test):,} rows; scoring models ...", flush=True)
    t0 = time.time()
    scores = score_test(test, cfg["paths"]["models_dir"], seed)
    print(f"  scored ({time.time() - t0:.0f}s)", flush=True)

    res = {"n_test": int(len(test)), "pre_registration": PRIMARY, "n_boot": n_boot,
           "dr_ate": {o: float(dr[f"psi_{o}"].mean()) for o in OUTCOMES},
           "ipw_ate": {o: float(dr[f"psi_ipw_{o}"].mean()) for o in OUTCOMES}, "outcomes": {}}
    curves, summaries = {}, {}
    for o in OUTCOMES:
        y, t, psi = test[o].to_numpy(), test["treatment"].to_numpy(), dr[f"psi_{o}"].to_numpy()
        table, cv = evaluate_scores(scores[o], y, t, psi, ks)
        table_ipw, _ = evaluate_scores(scores[o], y, t, dr[f"psi_ipw_{o}"].to_numpy(), ks)
        table = table.set_index("model")
        table["area_ipw"] = table_ipw.set_index("model")["area_dr"]
        curves[o] = cv
        print(f"  [{o}] bootstrap x{n_boot} ...", flush=True)
        boot = bootstrap_uplift(scores[o], psi, ks, n_boot=n_boot, seed=seed)
        summ = summarize_bootstrap(boot, PRIMARY["baseline"])
        summaries[o] = summ
        res["outcomes"][o] = {
            "point": table.to_dict(orient="index"),
            "bootstrap": summ.to_dict(orient="records"),
            "verdict": verdict(summ, PRIMARY["candidates"] + ["x_learner", "t_learner"], ks),
            "policy_per_1M_users": {m: [policy_value(s, dr, cfg["decision"], k) for k in ks] for m, s in scores[o].items()},
        }
        print(f"  [{o}] done ({time.time() - t0:.0f}s)", flush=True)

    # Console summary
    for o in OUTCOMES:
        p = res["outcomes"][o]["point"]
        print(f"\n=== TEST {o}: doubly robust (pts per targeted user) ===")
        print(f"  {'model':<12}{'area':>9}{'@10%':>9}{'@20%':>9}{'@30%':>9}{'area naive':>12}{'area IPW':>10}")
        for m in MODEL_ORDER:
            r = p[m]
            print(f"  {m:<12}{r['area_dr'] * 100:>+9.4f}{r['uplift@10_dr'] * 100:>+9.3f}{r['uplift@20_dr'] * 100:>+9.3f}"
                  f"{r['uplift@30_dr'] * 100:>+9.3f}{r['area_naive'] * 100:>+12.4f}{r['area_ipw'] * 100:>+10.4f}")
        print(f"  paired difference vs response model (95% bootstrap CI):")
        for v in res["outcomes"][o]["verdict"]:
            tag = "BEATS" if v["beats_baseline"] else ("WORSE" if v["worse_than_baseline"] else "no clear difference")
            print(f"    {v['model']:<11} {v['metric']:<10} {v['diff'] * 100:+.4f} ({v['lo'] * 100:+.4f}, {v['hi'] * 100:+.4f})  {tag}")

    rd = cfg["paths"]["reports_dir"]
    (rd / "metrics" / "test_evaluation.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"row_id": test["row_id"].to_numpy(),
                  **{f"{m}_{o}": scores[o][m] for o in OUTCOMES for m in MODEL_ORDER if m != "random"}}
                 ).to_parquet(cfg["paths"]["processed_dir"] / "test_scores.parquet", index=False)
    plot_test_curves(curves, rd / "figures" / "16_test_uplift_curves.png")
    plot_differences(summaries, rd / "figures" / "17_test_paired_differences.png", ks)
    print(f"\nreport -> {rd / 'metrics' / 'test_evaluation.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
