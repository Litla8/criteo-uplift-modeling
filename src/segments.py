"""Step 8: customer segments (persuadables, sure things, lost causes, sleeping dogs).

Labels are MODEL-BASED ESTIMATES, never observed facts: each user is seen under one condition
only. We assign labels from the S-learner's two predictions per user,
    baseline = P(visit | x, no ads)      uplift = P(visit | x, ads) - baseline,
with thresholds fixed on validation (configs/config.yaml -> segments), then check on the
untouched test split whether each segment's *measured* (doubly robust) uplift matches its label.

| Segment      | Rule                                   | Action           |
|--------------|----------------------------------------|------------------|
| persuadable  | uplift >= 1 pt                         | target           |
| sleeping dog | uplift < -0.2 pt                       | avoid            |
| sure thing   | baseline >= 10% and uplift in between  | don't pay        |
| lost cause   | everyone else (low baseline, ~0 uplift) | don't pay        |

Also: the expected potential-outcome mix inside each segment, feature profiles, and a
coverage check of which groups a 10% uplift-targeting policy leaves out.

    python -m src.segments        # ~3 min (scores test with the S-learner)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.eda import make_bins, smd_by_group
from src.ingestion import FEATURE_COLS
from src.uplift_metrics import Z95, _order

SEGMENTS = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]
SEG_LABELS = {"persuadable": "Persuadables", "sure_thing": "Sure things", "lost_cause": "Lost causes",
              "sleeping_dog": "Sleeping dogs"}
SEG_COLORS = {"persuadable": "#00b894", "sure_thing": "#257de0", "lost_cause": "#9c9c9c", "sleeping_dog": "#ec4647"}


def s_learner_arms(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predicted visit probability without (mu0) and with (mu1) ads from a fitted SLearner."""
    n = len(X)
    mu0 = model.model.predict_proba(X.assign(treatment=np.zeros(n, np.int8)))[:, 1]
    mu1 = model.model.predict_proba(X.assign(treatment=np.ones(n, np.int8)))[:, 1]
    return mu0, mu1


def assign_segments(mu0: np.ndarray, mu1: np.ndarray, uplift_high: float = 0.01,
                    uplift_negative: float = -0.002, baseline_high: float = 0.10) -> np.ndarray:
    tau = np.asarray(mu1) - np.asarray(mu0)
    return np.select([tau < uplift_negative, tau >= uplift_high, np.asarray(mu0) >= baseline_high],
                     ["sleeping_dog", "persuadable", "sure_thing"], default="lost_cause")


def potential_outcome_mix(mu0: np.ndarray, mu1: np.ndarray) -> pd.DataFrame:
    """Per-user probability of each principal type, given the model's two predictions.
    Without more assumptions only bounds exist; we use the standard 'maximal overlap' choice:
    sure thing = min(mu0, mu1), persuadable = max(mu1 - mu0, 0),
    sleeping dog = max(mu0 - mu1, 0), lost cause = 1 - max(mu0, mu1). Rows sum to 1."""
    mu0, mu1 = np.asarray(mu0, float), np.asarray(mu1, float)
    return pd.DataFrame({"p_persuadable": np.maximum(mu1 - mu0, 0), "p_sure_thing": np.minimum(mu0, mu1),
                         "p_lost_cause": 1 - np.maximum(mu0, mu1), "p_sleeping_dog": np.maximum(mu0 - mu1, 0)})


def _dr_ci(x: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    return m, m - Z95 * se, m + Z95 * se


def segment_table(seg: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, dr: pd.DataFrame) -> pd.DataFrame:
    """Size, predicted vs measured uplift (DR, 95% CI), baseline, relative lift, share of all
    incremental visits / conversions, and the expected potential-outcome mix per segment."""
    mix = potential_outcome_mix(mu0, mu1)
    pv, pc = dr["psi_visit"].to_numpy(), dr["psi_conversion"].to_numpy()
    rows = []
    for s in SEGMENTS:
        m = seg == s
        if not m.any():
            continue
        v, vlo, vhi = _dr_ci(pv[m])
        c, clo, chi = _dr_ci(pc[m])
        base = float(mu0[m].mean())
        rows.append({
            "segment": s, "users": int(m.sum()), "share": float(m.mean()),
            "baseline_visit": base, "predicted_uplift": float((mu1 - mu0)[m].mean()),
            "measured_uplift": v, "measured_lo": vlo, "measured_hi": vhi,
            "relative_lift": v / base if base > 0 else float("nan"),
            "conversion_uplift": c, "conversion_lo": clo, "conversion_hi": chi,
            "share_of_incremental_visits": float(pv[m].sum() / pv.sum()),
            "share_of_incremental_conversions": float(pc[m].sum() / pc.sum()),
            **{k: float(mix.loc[m, k].mean()) for k in mix.columns},
        })
    return pd.DataFrame(rows).set_index("segment")


def segment_profiles(X: pd.DataFrame, seg: np.ndarray) -> pd.DataFrame:
    """SMD of each feature, segment vs everyone else. Features are anonymised, so this says
    *that* segments differ, not *why* in business terms."""
    return pd.DataFrame({s: smd_by_group(X, seg == s) for s in SEGMENTS if (seg == s).any()}).T


def coverage_check(X: pd.DataFrame, mu0: np.ndarray, tau: np.ndarray, dr: pd.DataFrame, budget: float = 0.10,
                   features=("f3", "f6", "f8", "f9")) -> pd.DataFrame:
    """Who does a top-`budget` uplift policy leave out? For groups defined by baseline activity
    (deciles of predicted no-ads visit rate) and by bins of the most heterogeneous features:
    share targeted, and the measured uplift among the users we do NOT target. A group that is
    mostly excluded *and* still shows clear uplift among the excluded is being under-served."""
    n = len(tau)
    targeted = np.zeros(n, bool)
    targeted[_order(tau)[: int(round(budget * n))]] = True
    pv = dr["psi_visit"].to_numpy()
    groups = {"baseline decile": pd.qcut(pd.Series(mu0).rank(method="first"), 10, labels=False).to_numpy()}
    for f in features:
        groups[f"{f} bin"] = make_bins(X[f].reset_index(drop=True), 10).to_numpy()
    rows = []
    for gname, g in groups.items():
        for b in np.unique(g):
            m = g == b
            ex = m & ~targeted
            u, lo, hi = _dr_ci(pv[ex]) if ex.sum() > 1 else (float("nan"),) * 3
            ut = _dr_ci(pv[m & targeted])[0] if (m & targeted).sum() > 1 else float("nan")
            rows.append({"grouping": gname, "group": int(b), "users_share": float(m.mean()),
                         "share_targeted": float(targeted[m].mean()), "uplift_targeted": ut,
                         "uplift_excluded": u, "excluded_lo": lo, "excluded_hi": hi})
    out = pd.DataFrame(rows)
    out["underserved_flag"] = (out["share_targeted"] < budget / 2) & (out["excluded_lo"] > 0.005)
    return out


def plot_segments(table: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    segs = [s for s in SEGMENTS if s in table.index]
    y = np.arange(len(segs))[::-1]
    colors = [SEG_COLORS[s] for s in segs]
    names = [SEG_LABELS[s] for s in segs]
    t = table.loc[segs]
    axes[0].barh(y, t["share"] * 100, color=colors, height=0.6)
    for yi, v in zip(y, t["share"]):
        axes[0].text(v * 100 + 1, yi, f"{v:.1%}", va="center", fontsize=8)
    axes[0].set_title("Share of users")
    axes[0].set_xlim(0, 100)
    ax = axes[1]
    ax.barh(y, t["measured_uplift"] * 100, color=colors, height=0.6)
    ax.errorbar(t["measured_uplift"] * 100, y, xerr=[(t["measured_uplift"] - t["measured_lo"]) * 100,
                (t["measured_hi"] - t["measured_uplift"]) * 100], fmt="none", ecolor="#191919", capsize=3, lw=1)
    ax.scatter(t["predicted_uplift"] * 100, y, marker="|", s=250, color="#191919", zorder=3, label="predicted")
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_title("Visit uplift: measured on test (bar, 95% CI)\nvs predicted (tick)")
    ax.set_xlabel("pts")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[2]
    ax.barh(y, t["share_of_incremental_visits"] * 100, color=colors, height=0.6)
    for yi, v in zip(y, t["share_of_incremental_visits"]):
        ax.text(max(v * 100, 0) + 1, yi, f"{v:.0%}", va="center", fontsize=8)
    ax.set_title("Share of all incremental visits")
    ax.set_xlim(min(0, t["share_of_incremental_visits"].min() * 100 - 5), 110)
    for a in axes:
        a.set_yticks(y, names if a is axes[0] else [""] * len(y))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_landscape(mu0: np.ndarray, tau: np.ndarray, seg: np.ndarray, cfg_seg: dict, path, n_plot: int = 60_000, seed: int = 0) -> None:
    """Each dot is a test user (random subsample): baseline vs predicted uplift, coloured by segment."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tau), size=min(n_plot, len(tau)), replace=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for s in ["lost_cause", "sure_thing", "persuadable", "sleeping_dog"]:
        m = seg[idx] == s
        ax.scatter(mu0[idx][m] * 100, tau[idx][m] * 100, s=4, alpha=0.35, color=SEG_COLORS[s], label=SEG_LABELS[s], lw=0)
    ax.axhline(cfg_seg["uplift_high"] * 100, color="#666666", lw=1, ls="--")
    ax.axhline(cfg_seg["uplift_negative"] * 100, color="#666666", lw=1, ls="--")
    ax.axvline(cfg_seg["baseline_high"] * 100, color="#666666", lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("predicted visit probability without ads (%, log)")
    ax.set_ylabel("predicted visit uplift (pts)")
    ax.set_title("Segment map (60k random test users; labels are model estimates)")
    ax.legend(frameon=False, markerscale=4, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str]) -> int:
    import joblib

    from src.config import load_config
    from src.datasets import load_split, model_inputs
    from src.nuisance import load_dr

    cfg = load_config()
    sc = cfg["segments"]
    test, dr = load_split("test"), load_dr("test")
    assert (dr["row_id"].to_numpy() == test["row_id"].to_numpy()).all()
    X, _, _ = model_inputs(test, "visit")
    model = joblib.load(cfg["paths"]["models_dir"] / f"uplift_{sc['model']}_visit.joblib")
    print(f"scoring {len(test):,} test users with the {sc['model']} ...", flush=True)
    mu0, mu1 = s_learner_arms(model, X)
    tau = mu1 - mu0
    seg = assign_segments(mu0, mu1, sc["uplift_high"], sc["uplift_negative"], sc["baseline_high"])

    table = segment_table(seg, mu0, mu1, dr)
    profiles = segment_profiles(X, seg)
    cov = coverage_check(X, mu0, tau, dr, sc["policy_budget"])

    print("\n=== segments on test (visit; measured = doubly robust, 95% CI) ===")
    for s, r in table.iterrows():
        print(f"  {s:<13} {r['share']:>6.1%}  baseline {r['baseline_visit']:>6.2%}  predicted {r['predicted_uplift'] * 100:+.2f}  "
              f"measured {r['measured_uplift'] * 100:+.2f} ({r['measured_lo'] * 100:+.2f},{r['measured_hi'] * 100:+.2f})  "
              f"share of incr. visits {r['share_of_incremental_visits']:>5.0%}  conv {r['share_of_incremental_conversions']:>5.0%}")
    mix = potential_outcome_mix(mu0, mu1).mean()
    print("\nexpected potential-outcome mix over all test users: " + ", ".join(f"{k[2:]} {v:.2%}" for k, v in mix.items()))
    flagged = cov[cov["underserved_flag"]]
    print(f"\ncoverage check (top {sc['policy_budget']:.0%} policy): {len(flagged)} groups flagged as under-served")
    if len(flagged):
        print(flagged.round(4).to_string(index=False))

    rd = cfg["paths"]["reports_dir"]
    res = {"thresholds": sc, "segments": table.reset_index().to_dict(orient="records"),
           "population_mix": mix.to_dict(), "profiles_smd": profiles.round(3).to_dict(orient="index"),
           "coverage": cov.to_dict(orient="records")}
    (rd / "metrics" / "segments.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"row_id": test["row_id"].to_numpy(), "baseline": mu0, "uplift": tau, "segment": seg}).to_parquet(
        cfg["paths"]["processed_dir"] / "test_segments.parquet", index=False)
    plot_segments(table, rd / "figures" / "18_segments.png")
    plot_landscape(mu0, tau, seg, sc, rd / "figures" / "19_segment_map.png")
    print(f"\nreport -> {rd / 'metrics' / 'segments.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
