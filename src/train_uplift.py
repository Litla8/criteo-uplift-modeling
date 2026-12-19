"""Step 6: train S-, T-, X- and DR-learners and compare them with the response baseline.

Trained on the full train split; evaluated on validation with doubly robust scores that are
cross-fitted inside validation (src/nuisance.py), so evaluation shares no fitted model with
any candidate. The IPW-only score is reported as an assumption-light check. Test is untouched.

    python -m src.train_uplift                      # visit and conversion (~25 min)
    python -m src.train_uplift --outcome visit      # one outcome
    python -m src.train_uplift --dev                # 10% train subset (fast, for development)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.datasets import load_split, model_inputs
from src.train_baselines import policy_value
from src.uplift_metrics import Z95, _order, evaluate_scores, uplift_curve
from src.uplift_models import DRLearner, SLearner, TLearner, XLearner

OUTCOMES = ("visit", "conversion")
MODEL_ORDER = ["random", "response", "s_learner", "t_learner", "x_learner", "dr_learner"]
LABELS = {"random": "random", "response": "response model (baseline)", "s_learner": "S-learner",
          "t_learner": "T-learner", "x_learner": "X-learner", "dr_learner": "DR-learner"}
COLORS = {"random": "#9c9c9c", "response": "#191919", "s_learner": "#257de0", "t_learner": "#f47230",
          "x_learner": "#00b894", "dr_learner": "#6a4ce2"}


def train_learners(train: pd.DataFrame, outcome: str, seed: int = 42, verbose: bool = True) -> dict:
    X, t, y = model_inputs(train, outcome)
    t0 = time.time()
    models = {}
    models["s_learner"] = SLearner(seed).fit(X, t, y)
    if verbose:
        print(f"  [{outcome}] S-learner ({time.time() - t0:.0f}s)", flush=True)
    models["t_learner"] = TLearner(seed).fit(X, t, y)
    if verbose:
        print(f"  [{outcome}] T-learner ({time.time() - t0:.0f}s)", flush=True)
    models["x_learner"] = XLearner(seed, first_stage=models["t_learner"]).fit(X, t, y)
    if verbose:
        print(f"  [{outcome}] X-learner ({time.time() - t0:.0f}s)", flush=True)
    models["dr_learner"] = DRLearner(seed).fit(X, t, y)
    if verbose:
        print(f"  [{outcome}] DR-learner ({time.time() - t0:.0f}s)", flush=True)
    return models


def uplift_calibration(tau: np.ndarray, psi: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted uplift vs doubly robust measured uplift per decile of predicted uplift
    (decile 0 = highest predictions). A well-calibrated model lies on the diagonal."""
    order = _order(tau)
    b = np.empty(len(tau), int)
    b[order] = np.arange(len(tau)) * n_bins // len(tau)
    d = pd.DataFrame({"bin": b, "pred": tau, "psi": psi})
    g = d.groupby("bin").agg(pred=("pred", "mean"), measured=("psi", "mean"),
                             se=("psi", lambda x: x.std(ddof=1) / np.sqrt(len(x))))
    g["lo"], g["hi"] = g["measured"] - Z95 * g["se"], g["measured"] + Z95 * g["se"]
    return g.reset_index()


def evaluate_outcome(scores: dict, valid: pd.DataFrame, dr: pd.DataFrame, outcome: str, ks) -> dict:
    y, t = valid[outcome].to_numpy(), valid["treatment"].to_numpy()
    table_dr, curves = evaluate_scores(scores, y, t, dr[f"psi_{outcome}"].to_numpy(), ks)
    table_ipw, _ = evaluate_scores(scores, y, t, dr[f"psi_ipw_{outcome}"].to_numpy(), ks)
    table = table_dr.set_index("model")
    table["area_ipw"] = table_ipw.set_index("model")["area_dr"]
    for k in ks:
        table[f"uplift@{int(k * 100)}_ipw"] = table_ipw.set_index("model")[f"uplift@{int(k * 100)}_dr"]
    calib = {m: uplift_calibration(s, dr[f"psi_{outcome}"].to_numpy()) for m, s in scores.items()
             if m not in ("random", "response")}
    pred_vs_dr = {m: {"mean_predicted_uplift": float(np.mean(s)), "dr_ate": float(dr[f"psi_{outcome}"].mean())}
                  for m, s in scores.items() if m not in ("random", "response")}
    return {"table": table, "curves": curves, "calibration": calib, "level": pred_vs_dr}


def plot_curves(ev: dict, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, o in zip(axes, OUTCOMES):
        if o not in ev:
            continue
        curves = ev[o]["curves"]
        for m in MODEL_ORDER:
            if m in curves:
                c = curves[m]
                ax.plot(c["fraction"] * 100, c["gain_dr"] * 100, color=COLORS[m], lw=2.2 if m != "response" else 1.6,
                        ls="--" if m == "response" else "-", label=LABELS[m])
        for k in (10, 20, 30):
            ax.axvline(k, color="#e7e7e7", lw=1, zorder=0)
        ax.set_xlim(0, 60)
        ax.set_xlabel("users targeted, ranked by score (%)")
        ax.set_ylabel(f"incremental {o}s per 100 users")
        ax.set_title(f"{o}: doubly robust uplift curves (validation, first 60%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(ev: dict, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, o in zip(axes, OUTCOMES):
        if o not in ev:
            continue
        lim = 0
        for m in ("s_learner", "t_learner", "x_learner", "dr_learner"):
            c = ev[o]["calibration"][m]
            ax.errorbar(c["pred"] * 100, c["measured"] * 100, yerr=[(c["measured"] - c["lo"]) * 100, (c["hi"] - c["measured"]) * 100],
                        fmt="o-", color=COLORS[m], label=LABELS[m], ms=4, lw=1.5, capsize=2)
            lim = max(lim, c["pred"].max() * 100, c["hi"].max() * 100)
        ax.plot([0, lim], [0, lim], color="#c2c2c2", ls="--", lw=1)
        ax.axhline(0, color="#e7e7e7", lw=1)
        ax.set_xlabel(f"mean predicted {o} uplift in decile (pts)")
        ax.set_ylabel("measured uplift, doubly robust (pts)")
        ax.set_title(f"{o}: uplift calibration by decile (validation)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_table(o: str, table: pd.DataFrame) -> None:
    print(f"\n=== {o}: validation uplift ranking (pts per targeted user; DR primary, IPW check) ===")
    print(f"  {'model':<12}{'area DR':>9}{'area IPW':>10}{'@10% DR':>9}{'95% CI':>17}{'@20%':>8}{'@30%':>8}{'@10% IPW':>10}")
    for m in MODEL_ORDER:
        if m not in table.index:
            continue
        r = table.loc[m]
        print(f"  {m:<12}{r['area_dr'] * 100:>+9.4f}{r['area_ipw'] * 100:>+10.4f}{r['uplift@10_dr'] * 100:>+9.3f}"
              f"  ({r['uplift@10_dr_lo'] * 100:+.2f},{r['uplift@10_dr_hi'] * 100:+.2f}){r['uplift@20_dr'] * 100:>+8.3f}"
              f"{r['uplift@30_dr'] * 100:>+8.3f}{r['uplift@10_ipw'] * 100:>+10.3f}")


def main(argv: list[str]) -> int:
    import joblib

    from src.config import load_config
    from src.nuisance import load_dr

    cfg = load_config()
    dev = "--dev" in argv
    outcomes = [argv[argv.index("--outcome") + 1]] if "--outcome" in argv else list(OUTCOMES)
    seed, ks = cfg["split"]["random_seed"], tuple(cfg["decision"]["budget_fractions"])
    train, valid, dr = load_split("train", dev=dev), load_split("valid"), load_dr("valid")
    assert (dr["row_id"].to_numpy() == valid["row_id"].to_numpy()).all()
    print(f"train {len(train):,} rows{' (dev subset)' if dev else ''}; valid {len(valid):,} rows")
    md, rd = cfg["paths"]["models_dir"], cfg["paths"]["reports_dir"]
    Xv, _, _ = model_inputs(valid, "visit")  # features only (leakage contract)

    results, ev, all_scores = {}, {}, {}
    for o in outcomes:
        models = train_learners(train, o, seed)
        rng = np.random.default_rng(seed)
        scores = {"random": rng.random(len(valid)),
                  "response": joblib.load(md / f"response_treated_{o}.joblib").predict_proba(Xv)[:, 1]}
        for name, m in models.items():
            scores[name] = m.predict(Xv)
            joblib.dump(m, md / f"uplift_{name}_{o}{'_dev' if dev else ''}.joblib")
        ev[o] = evaluate_outcome(scores, valid, dr, o, ks)
        all_scores[o] = scores
        print_table(o, ev[o]["table"])
        results[o] = {
            "ranking": ev[o]["table"].to_dict(orient="index"),
            "mean_predicted_vs_dr_ate": ev[o]["level"],
            "calibration": {m: c.to_dict(orient="records") for m, c in ev[o]["calibration"].items()},
            "policy_per_1M_users": {m: [policy_value(s, dr, cfg["decision"], k) for k in ks] for m, s in scores.items()},
        }
    # Rank agreement between models (Spearman on validation predictions)
    for o in outcomes:
        s = pd.DataFrame({m: all_scores[o][m] for m in MODEL_ORDER if m != "random"})
        results[o]["spearman_between_scores"] = s.corr(method="spearman").round(3).to_dict()

    (rd / "metrics").mkdir(parents=True, exist_ok=True)
    name = "uplift_models_dev.json" if dev else "uplift_models.json"
    (rd / "metrics" / name).write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    if not dev and len(outcomes) == 2:
        plot_curves(ev, rd / "figures" / "14_uplift_model_curves.png")
        plot_calibration(ev, rd / "figures" / "15_uplift_calibration.png")
    print(f"\nmetrics -> {rd / 'metrics' / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
