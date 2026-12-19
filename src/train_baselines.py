"""Step 5: response baselines, evaluated as *targeting* policies.

Baselines (all trained on the train split, evaluated on validation):
- random                : target users at random (the floor)
- response_treated      : P(outcome | x) trained on treated users only. What a team does when it
                          models "who responds to our campaign".
- response_all          : P(outcome | x) on all users, ignoring treatment (treatment-agnostic)

Each is judged two ways:
1. As a classifier (AUC, log loss, calibration): how well it predicts who visits / converts.
2. As a targeting policy (uplift curve, area above random, uplift@10/20/30%, net value),
   using doubly robust scores from src/nuisance.py. This is what matters for the decision.

    python -m src.train_baselines            # full train / valid (~3 min)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.datasets import load_split, model_inputs
from src.uplift_metrics import evaluate_scores

OUTCOMES = ("visit", "conversion")


def fit_response(X: pd.DataFrame, y: np.ndarray, seed: int = 42, early_stopping_frac: float = 0.1):
    """LightGBM classifier with early stopping on an internal slice of the training data
    (validation stays untouched for evaluation)."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    hold = rng.random(len(y)) < early_stopping_frac
    model = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=1000,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1)
    model.fit(X[~hold], y[~hold], eval_set=[(X[hold], y[hold])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    return {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)), "mean_pred": float(p.mean()), "mean_obs": float(y.mean())}


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    return pd.DataFrame({"p": p, "y": y, "bin": q}).groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))


def policy_value(score: np.ndarray, dr: pd.DataFrame, decision: dict, k: float, seed: int = 0) -> dict:
    """Doubly robust incremental visits, conversions and net value when targeting the top-k
    fraction, scaled to 1 million eligible users."""
    from src.uplift_metrics import _order

    n = len(score)
    top = _order(score, seed)[: int(round(k * n))]
    scale = 1_000_000 / n
    inc_v = dr["psi_visit"].to_numpy()[top].sum() * scale
    inc_c = dr["psi_conversion"].to_numpy()[top].sum() * scale
    contacts = len(top) * scale
    value = decision["value_per_visit"] * inc_v + decision["value_per_conversion"] * inc_c
    return {"k": k, "contacts": contacts, "incremental_visits": float(inc_v), "incremental_conversions": float(inc_c),
            "gross_value": float(value), "cost": float(contacts * decision["cost_per_contact"]),
            "net_value": float(value - contacts * decision["cost_per_contact"]),
            "cost_per_incremental_conversion": float(contacts * decision["cost_per_contact"] / inc_c) if inc_c > 0 else None}


def run(train: pd.DataFrame, valid: pd.DataFrame, dr: pd.DataFrame, decision: dict, ks=(0.1, 0.2, 0.3),
        seed: int = 42, verbose: bool = True) -> dict:
    assert (dr["row_id"].to_numpy() == valid["row_id"].to_numpy()).all(), "DR scores must align with valid rows"
    t_tr = train["treatment"].to_numpy()
    rng = np.random.default_rng(seed)
    models, scores, res = {}, {o: {"random": rng.random(len(valid))} for o in OUTCOMES}, {"classification": {}}
    calib = {}
    t0 = time.time()
    for o in OUTCOMES:
        X, _, y = model_inputs(train, o)
        Xv, _, yv = model_inputs(valid, o)
        for name, mask in (("response_treated", t_tr == 1), ("response_all", np.ones(len(train), bool))):
            m = fit_response(X[mask], y[mask], seed)
            models[f"{name}_{o}"] = m
            p = m.predict_proba(Xv)[:, 1]
            scores[o][name] = p
            res["classification"][f"{name}_{o}"] = {**classification_metrics(yv, p), "n_trees": int(m.best_iteration_ or m.n_estimators)}
            calib[f"{name}_{o}"] = calibration_table(yv, p)
            if verbose:
                r = res["classification"][f"{name}_{o}"]
                print(f"  {name}_{o}: AUC {r['auc']:.4f}, trees {r['n_trees']} ({time.time() - t0:.0f}s)", flush=True)

    res["uplift"], curves = {}, {}
    tv = valid["treatment"].to_numpy()
    for o in OUTCOMES:
        table, cv = evaluate_scores(scores[o], valid[o].to_numpy(), tv, dr[f"psi_{o}"].to_numpy(), ks)
        res["uplift"][o] = table.set_index("model").to_dict(orient="index")
        curves[o] = cv
    # Business view: rank by the visit-response score (or conversion-response score) and value both outcomes
    res["policy"] = {}
    for o in OUTCOMES:
        for name, s in scores[o].items():
            res["policy"][f"{name}_{o}"] = [policy_value(s, dr, decision, k) for k in ks]
    from src.uplift_metrics import uplift_by_score_bins

    bins = uplift_by_score_bins(scores["visit"]["response_treated"], dr["psi_visit"].to_numpy(),
                                dr["mu0_visit"].to_numpy(), n_bins=20)
    res["visit_uplift_by_response_ventile"] = bins.to_dict(orient="records")
    return {"results": res, "models": models, "curves": curves, "calibration": calib, "scores": scores, "bins": bins}


def plot_all(out: dict, fig_dir, ate: dict) -> None:
    import matplotlib.pyplot as plt

    colors = {"random": "#9c9c9c", "response_treated": "#257de0", "response_all": "#f47230"}
    labels = {"random": "random", "response_treated": "response model (treated users)",
              "response_all": "response model (all users)"}

    # 11: calibration of the response models
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, o in zip(axes, OUTCOMES):
        for name in ("response_treated", "response_all"):
            c = out["calibration"][f"{name}_{o}"]
            ax.plot(c["pred"] * 100, c["obs"] * 100, "o-", color=colors[name], label=labels[name], lw=2, ms=5)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], color="#c2c2c2", lw=1, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(f"predicted {o} rate (%)"); ax.set_ylabel(f"observed {o} rate (%)")
        ax.set_title(f"{o}: calibration by decile (validation)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "11_response_calibration.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 12: doubly robust uplift curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, o in zip(axes, OUTCOMES):
        for name, c in out["curves"][o].items():
            ax.plot(c["fraction"] * 100, c["gain_dr"] * 100, color=colors[name], lw=2, label=labels[name])
        ax.axhline(ate[o] * 100, color="#666666", lw=1, ls=":")
        ax.text(2, ate[o] * 100, "everyone targeted", va="bottom", fontsize=8, color="#666666")
        for k in (10, 20, 30):
            ax.axvline(k, color="#e7e7e7", lw=1, zorder=0)
        ax.set_xlabel("users targeted, ranked by score (%)")
        ax.set_ylabel(f"incremental {o}s per 100 users")
        ax.set_title(f"{o}: doubly robust uplift curve (validation)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "12_baseline_uplift_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_response_vs_uplift(bins: pd.DataFrame, path) -> None:
    """Figure 13: per 5% slice of the visit-response ranking, baseline visit rate vs DR uplift."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = bins["top_pct"]
    ax = axes[0]
    ax.bar(x - 1.2, bins["baseline"] * 100, width=2.3, color="#9dc8f7", label="visit rate without ads (baseline)")
    ax.bar(x + 1.2, bins["uplift"] * 100, width=2.3, color="#257de0", label="uplift from targeting (DR)")
    ax.errorbar(x + 1.2, bins["uplift"] * 100, yerr=[(bins["uplift"] - bins["lo"]) * 100, (bins["hi"] - bins["uplift"]) * 100],
                fmt="none", ecolor="#191919", lw=1, capsize=2)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("5% slice of users, ranked by response score (top first)")
    ax.set_ylabel("percentage points (symlog)")
    ax.set_title("High responders have high baselines and high uplift")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    top = bins[bins["top_pct"] <= 35]  # beyond this the uplift CIs include zero and the ratio is noise
    ax.plot(top["top_pct"], top["relative_lift"] * 100, "o-", color="#f47230", lw=2)
    ax.set_xlabel("5% slice of users, ranked by response score (top first)")
    ax.set_ylabel("relative lift (uplift / baseline, %)")
    ax.set_title("...but the top responders gain the least relative to their baseline")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_summary(res: dict) -> None:
    print("\n=== classification (validation) ===")
    for k, r in res["classification"].items():
        print(f"  {k:<28} AUC {r['auc']:.4f}  logloss {r['log_loss']:.5f}  mean pred {r['mean_pred']:.5f} vs obs {r['mean_obs']:.5f}")
    for o in OUTCOMES:
        print(f"\n=== uplift ranking on {o} (validation, doubly robust; pts per targeted user) ===")
        for name, r in res["uplift"][o].items():
            print(f"  {name:<18} area {r['area_dr'] * 100:+.4f} | " + "  ".join(
                f"@{k}%: {r[f'uplift@{k}_dr'] * 100:+.3f} ({r[f'uplift@{k}_dr_lo'] * 100:+.3f},{r[f'uplift@{k}_dr_hi'] * 100:+.3f})"
                for k in (10, 20, 30)))
    print("\n=== policy value per 1M users (DR; scenario values) ===")
    for name, rows in res["policy"].items():
        print(f"  {name:<28} " + "  ".join(f"@{int(r['k'] * 100)}%: net {r['net_value']:>8,.0f} (conv {r['incremental_conversions']:,.0f})" for r in rows))


def main(argv: list[str]) -> int:
    import joblib

    from src.config import load_config
    from src.nuisance import load_dr

    cfg = load_config()
    train, valid = load_split("train"), load_split("valid")
    dr = load_dr("valid")
    print(f"train {len(train):,} rows, valid {len(valid):,} rows")
    out = run(train, valid, dr, cfg["decision"], tuple(cfg["decision"]["budget_fractions"]), cfg["split"]["random_seed"])
    res = out["results"]
    print_summary(res)
    md, rd = cfg["paths"]["models_dir"], cfg["paths"]["reports_dir"]
    for name, m in out["models"].items():
        joblib.dump(m, md / f"{name}.joblib")
    (rd / "metrics").mkdir(parents=True, exist_ok=True)
    (rd / "metrics" / "baselines.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    ate = {o: float(dr[f"psi_{o}"].mean()) for o in OUTCOMES}
    plot_all(out, rd / "figures", ate)
    plot_response_vs_uplift(out["bins"], rd / "figures" / "13_response_vs_uplift.png")
    print(f"\nmetrics -> {rd / 'metrics' / 'baselines.json'}; models -> {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
