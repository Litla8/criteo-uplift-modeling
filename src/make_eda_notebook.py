"""Generate notebooks/01_eda.ipynb (experiment understanding + EDA).

Keeping the notebook as code makes it reviewable and reproducible:
    python -m src.make_eda_notebook
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""
from __future__ import annotations

import nbformat as nbf

from src.config import PROJECT_ROOT

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("md", s.strip()))


def code(s: str) -> None:
    CELLS.append(("code", s.strip()))


md("""
# 01 · Understanding the Experiment and Exploratory Data Analysis

**Goal:** before modelling, make sure the Criteo data really is a randomised experiment we can
trust, understand what each column means causally, and look for signs that the ad effect
differs between users (without heterogeneity there is nothing for an uplift model to find).

Questions:
1. Is treatment assignment randomised as the documentation claims? (ratio, balance, predictability)
2. Is the file ordered in a way that could bias samples or splits?
3. What does `exposure` mean, and why can't we use it?
4. How big is the average effect on visits and conversions, and how does the funnel work?
5. What do the 12 anonymised features look like?
6. Does the effect on visits differ across feature values? Is "likely to visit" the same as "persuadable"?
7. Is conversion uplift estimable at the individual level, or only visit uplift?
8. What does all this mean for splits, models and evaluation (Step 3 onward)?

The **full data** (13,979,592 rows) is used for every number. The 10% sample is used only for
plots that would be slow on 14M points. Figures go to `reports/figures/`.
""")

code("""
import json
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config
from src.eda import (binned_uplift, diff_ci, rate_ci, smd_by_group, smd_null_sd,
                     treatment_predictability)
from src.ingestion import FEATURE_COLS, load_data

cfg = load_config()
FIG = cfg["paths"]["reports_dir"] / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Palette: treatment / control / third group, plus chart ink
C_T, C_C, C_3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11,
})

def save(fig, name):
    fig.savefig(FIG / name)
    plt.show()

df = load_data()                       # full data, ~0.9 GB in memory
sample = load_data(sample=True)        # 10% stratified sample, for plots only
report = json.loads((cfg["paths"]["reports_dir"] / "data_validation.json").read_text())
T = df["treatment"] == 1
print(f"full: {len(df):,} rows | sample: {len(sample):,} rows | Step 1 validation: "
      f"{'PASS' if report['passed'] else 'FAIL'}")
""")

md("""
## 1. Treatment assignment: ratio and design

Criteo built the dataset from **several advertisers' incrementality tests**. Each test randomly
held some users out of ad targeting. The tests had different treatment ratios, so Criteo
**sub-sampled every test to the same 85% treatment ratio** (the v2 fix). Otherwise the hidden
test id would be a confounder: a test with a high treated share and a high visit rate would
make treatment look effective even if it wasn't. Users were followed for **2 weeks**.
(Source: Diemert et al., arXiv:2111.10106.)
""")

code("""
n_t, n_c = int(T.sum()), int((~T).sum())
print(f"treatment: {n_t:,}   control: {n_c:,}   treated share: {n_t / len(df):.6f}")
print("SRM check from Step 1:", next(c["detail"] for c in report["checks"] if c["name"] == "no_sample_ratio_mismatch"))
""")

md("""
## 2. Is the file shuffled?

If the CSV is ordered (by advertiser test, time, or anything else), then reading the first N rows,
or splitting by row position, gives a biased sample. We look at the treated share and visit rate
in consecutive blocks of 250,000 rows.
""")

code("""
block = df["row_id"] // 250_000
by_block = df.groupby(block).agg(treated_share=("treatment", "mean"), visit_rate=("visit", "mean"),
                                 f0_mean=("f0", "mean"))
fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
axes[0].plot(by_block.index, by_block["treated_share"], color=C_T, lw=2)
axes[0].axhline(0.85, color=INK2, lw=1, ls="--")
axes[0].text(1, 0.80, "design 85%", ha="left", va="top", color=INK2)
axes[0].set_ylabel("treated share")
axes[0].set_title("Treated share and visit rate along the file (blocks of 250k rows)")
axes[1].plot(by_block.index, by_block["visit_rate"] * 100, color=C_C, lw=2)
axes[1].set_ylabel("visit rate (%)")
axes[1].set_xlabel("block number (row position in the raw CSV / 250,000)")
save(fig, "01_file_order.png")
print(f"blocks with 100% treatment: {(by_block['treated_share'] == 1).sum()} of {len(by_block)}")
print(f"treated share of the first 1M rows: {df['treatment'].iloc[:1_000_000].mean():.3f}")
""")

md("""
**The file is not shuffled.** Long stretches contain only treated users, followed by stretches of
only control users, and the visit rate jumps between plateaus (about 2.5%, 6% and 8.5%). This looks
like the concatenation of several advertisers' tests, each stored as treated rows then control rows. Consequences:
- Never use `nrows=` or the first N rows as a sample. `src/ingestion.py` samples every chunk
  with the same fraction per treatment x visit stratum, so the 10% sample is unbiased.
- Splits in Step 3 must be **random and stratified**, never by row position.
""")

md("""
## 3. Covariate balance and treatment predictability

Under randomisation the 12 features should look the same in both arms. We check two ways:
- **Standardised mean differences (SMD)**, against the usual 0.1 rule *and* against what chance
  alone would produce with 14M rows.
- **Can a model predict treatment from the features?** Under perfect randomisation the
  held-out AUC is 0.5.
""")

code("""
smd_tc = smd_by_group(df, T)
null_sd = smd_null_sd(n_t, n_c)
bal = pd.DataFrame({"smd": smd_tc.round(4), "smd / chance_sd": (smd_tc / null_sd).round(1)})
print(f"SD of an SMD under pure chance with these sample sizes: {null_sd:.5f}")
bal.T
""")

code("""
pred = treatment_predictability(sample, seed=cfg["sample"]["random_seed"])
print(f"held-out AUC predicting treatment from features: {pred['auc']:.4f}")
print(f"same model on shuffled labels (pure chance):     {pred['auc_shuffled_labels']:.4f}")
print("predicted treatment probability, quantiles:",
      {k: round(v, 3) for k, v in pred["propensity_quantiles"].items()})
""")

md("""
**Reading this.** Every |SMD| is below the 0.1 rule of thumb (largest about 0.05, on `f3`), so
the arms are well balanced in practical terms. But with 14M rows, SMDs of 0.02 to 0.05 are tens of
"chance standard deviations" away from zero, and a model predicts treatment slightly better than
chance (AUC just above 0.5). So the pooled data is **not perfectly randomised at the row level**.
The likely reason is the multi-test construction: sub-sampling to 85% per test fixes the ratio, but
small differences between tests remain.

**Decisions:**
- The imbalance is small and the predicted treatment probability stays in a narrow band
  (no user is near 0 or 1), so **overlap/positivity is not a concern** and simple
  treatment-vs-control comparisons are a sound primary analysis.
- In Step 4 we will check that the **covariate-adjusted** ATE (regression / inverse propensity
  weighting) agrees with the simple difference. If it does, the residual imbalance is harmless.
- Uplift evaluation (Step 7) will be run on a random held-out split where the same small
  imbalance applies to every model equally.
""")

md("""
## 4. Exposure: what it means and why we can't use it

`treatment = 1` means a user **could** be targeted. Whether they actually saw an ad
(`exposure = 1`) depends on ad auctions and on how active the user is online, which happens
**after** assignment. Only 3.6% of treated users were exposed.
""")

code("""
ctrl = df[~T]
tr_unexp = df[T & (df["exposure"] == 0)]
tr_exp = df[T & (df["exposure"] == 1)]
groups = {"control": ctrl, "treated, not exposed": tr_unexp, "treated, exposed": tr_exp}
rows = []
for name, g in groups.items():
    p, lo, hi = rate_ci(int(g["visit"].sum()), len(g))
    rows.append({"group": name, "users": len(g), "visit_rate": p, "lo": lo, "hi": hi})
exp_tab = pd.DataFrame(rows).set_index("group")

fig, ax = plt.subplots(figsize=(7, 3.2))
colors = [C_C, C_T, C_3]
y = np.arange(len(exp_tab))
ax.barh(y, exp_tab["visit_rate"] * 100, color=colors, height=0.55)
ax.errorbar(exp_tab["visit_rate"] * 100, y,
            xerr=[(exp_tab["visit_rate"] - exp_tab["lo"]) * 100, (exp_tab["hi"] - exp_tab["visit_rate"]) * 100],
            fmt="none", ecolor=INK, capsize=3, lw=1)
for i, (name, r) in enumerate(exp_tab.iterrows()):
    ax.text(r["visit_rate"] * 100 + 0.8, i, f"{r['visit_rate']:.2%}  (n={r['users']:,})", va="center", color=INK)
ax.set_yticks(y, exp_tab.index)
ax.set_xlabel("visit rate (%)")
ax.set_xlim(0, exp_tab["visit_rate"].max() * 100 * 1.35)
ax.set_title("Exposed users are a selected group, not a fair comparison")
ax.grid(axis="y", visible=False)
save(fig, "02_exposure_selection.png")
exp_tab.round(5)
""")

code("""
smd_exp = smd_by_group(df[T], df.loc[T, "exposure"] == 1)
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(FEATURE_COLS))
ax.bar(x - 0.2, smd_tc.values, width=0.38, color=C_T, label="treatment vs control")
ax.bar(x + 0.2, smd_exp.values, width=0.38, color=C_3, label="exposed vs not exposed (treated only)")
ax.axhspan(-0.1, 0.1, color=GRID, alpha=0.6, lw=0)
ax.axhline(0, color="#c2c2c2", lw=1)
ax.set_xticks(x, FEATURE_COLS)
ax.set_ylabel("standardised mean difference")
ax.set_title("Randomised arms are balanced; exposed vs unexposed users are very different")
ax.legend(frameon=False, loc="lower left")
save(fig, "03_balance_vs_exposure.png")
print("max |SMD| treatment vs control:", round(smd_tc.abs().max(), 3))
print("max |SMD| exposed vs unexposed:", round(smd_exp.abs().max(), 3))
""")

md("""
Treated users who were **not** exposed visit *less* than control users, and exposed users visit
at more than 40%. Exposed users differ from unexposed users by more than one standard deviation
on several features. Exposure is selected, so **"exposed vs. not exposed" is not a causal
comparison**, and conditioning on exposure (as a feature or a filter) would break randomisation.

What we *can* estimate is the **intent-to-treat (ITT) effect** of being targetable. Because
control users can never be exposed (one-sided non-compliance), the ITT divided by the exposure
rate gives the **effect on users who actually saw an ad** (complier average causal effect, CACE),
under the assumption that targeting affects visits *only* through ad exposure:
""")

code("""
ate_visit = diff_ci(int(df.loc[T, "visit"].sum()), n_t, int(ctrl["visit"].sum()), n_c)
exp_rate = df.loc[T, "exposure"].mean()
cace = ate_visit["uplift"] / exp_rate
print(f"ITT effect on visit:  {ate_visit['uplift']:+.4%}  (95% CI {ate_visit['lo']:+.4%} to {ate_visit['hi']:+.4%})")
print(f"exposure rate in treatment: {exp_rate:.4%}")
print(f"CACE (effect of actually seeing an ad, IV estimate): {cace:+.2%} visit probability")
""")

md("""
Roughly **+29 points** of visit probability for users who actually saw an ad. That number is
useful context, but our decision (whom to *target*) acts on assignment, so all models predict the
**ITT uplift**, with `exposure` excluded.

## 5. Outcomes and the visit-to-conversion funnel
""")

code("""
rows = []
for y_col in ("visit", "conversion"):
    d = diff_ci(int(df.loc[T, y_col].sum()), n_t, int(ctrl[y_col].sum()), n_c)
    rows.append({"outcome": y_col, "control": d["rate_c"], "treatment": d["rate_t"],
                 "uplift": d["uplift"], "ci_lo": d["lo"], "ci_hi": d["hi"],
                 "relative_lift": d["uplift"] / d["rate_c"], "uplift / se": d["uplift"] / d["se"]})
# conversion among visitors: does treatment also change how often a visit becomes a purchase?
vis = df[df["visit"] == 1]
vt, vc = vis["treatment"] == 1, vis["treatment"] == 0
d = diff_ci(int(vis.loc[vt, "conversion"].sum()), int(vt.sum()), int(vis.loc[vc, "conversion"].sum()), int(vc.sum()))
rows.append({"outcome": "conversion | visit", "control": d["rate_c"], "treatment": d["rate_t"],
             "uplift": d["uplift"], "ci_lo": d["lo"], "ci_hi": d["hi"],
             "relative_lift": d["uplift"] / d["rate_c"], "uplift / se": d["uplift"] / d["se"]})
outcomes = pd.DataFrame(rows).set_index("outcome")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, (name, r) in zip(axes, outcomes.iterrows()):
    vals = [r["control"] * 100, r["treatment"] * 100]
    ax.bar([0, 1], vals, color=[C_C, C_T], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}%", ha="center", va="bottom", color=INK)
    ax.set_xticks([0, 1], ["control", "treatment"])
    ax.set_title(f"{name}\\nlift {r['uplift']*100:+.3f} pts ({r['relative_lift']:+.0%})")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("rate (%)")
fig.suptitle("Average effect of ad targeting (full data, naive difference; formal CIs in Step 4)", y=1.04)
save(fig, "04_outcome_rates.png")
outcomes.round(6)
""")

md("""
Targeting raises visits by about 1 point (+27%) and conversions by about 0.12 points (+59%).
Conversion = visit rate x conversion-per-visit, and **both** factors rise: visitors from the
treatment arm also convert more often (6.4% vs 5.1%, +25%). On a log scale the conversion lift splits
roughly half and half between "more visits" and "better visits". So visit uplift is a useful
ranking signal, but it does **not** capture the whole conversion effect: the policy step must value
conversions directly, not just multiply incremental visits by a fixed conversion rate.

## 6. The 12 anonymised features
""")

code("""
prof = pd.DataFrame({
    "distinct values": df[FEATURE_COLS].nunique(),
    "share at most common value": [df[c].value_counts(normalize=True).iloc[0] for c in FEATURE_COLS],
    "min": df[FEATURE_COLS].min(), "median": df[FEATURE_COLS].median(), "max": df[FEATURE_COLS].max(),
}).round(3)
prof
""")

code("""
fig, axes = plt.subplots(3, 4, figsize=(12, 7.2))
for ax, c in zip(axes.flat, FEATURE_COLS):
    lo, hi = sample[c].quantile([0.001, 0.999])
    bins = np.linspace(lo, hi, 50) if hi > lo else 10
    for t_val, col, lab in ((1, C_T, "treatment"), (0, C_C, "control")):
        ax.hist(sample.loc[sample["treatment"] == t_val, c].clip(lo, hi), bins=bins, density=True,
                histtype="step", lw=1.8, color=col, label=lab)
    ax.set_title(c)
    ax.set_yscale("log")
    ax.tick_params(labelsize=8)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Feature distributions by arm (10% sample, log density, 0.1-99.9% range)", y=1.01)
fig.tight_layout()
save(fig, "05_feature_distributions.png")
""")

code("""
corr = df[FEATURE_COLS].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(corr, cmap=sns.diverging_palette(250, 25, s=80, l=55, as_cmap=True), center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, square=True, cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Spearman correlation between features")
save(fig, "06_feature_correlation.png")
strong = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
strong[strong.abs() > 0.6].round(2).sort_values()
""")

md("""
The features are anonymised projections: they can't be named in business terms. Several are
**very coarse**: most rows sit on one single value (e.g. `f1`, `f4`, `f5`, `f7`, `f10`, `f11`).
For those, the interesting information is in the minority of rows *away* from the common value.
Two pairs are perfectly rank-correlated (`f4`/`f10` and `f5`/`f7`, Spearman ±1.00), so each
pair carries one piece of ordering information; `f2`/`f8` are also strongly related. This is harmless
for tree models, but feature importance will be split across the pairs and must be read with care. Distributions overlap almost perfectly between arms.

## 7. Does the effect differ between users? (heterogeneity)

For each feature we split users into quantile bins (ties kept together, so coarse features get
fewer bins) and compute the visit uplift inside each bin with a 95% CI. If the uplift were the same
everywhere, an uplift model would have nothing to learn.
""")

code("""
het = pd.concat([binned_uplift(df, c, "visit", n_bins=10) for c in FEATURE_COLS], ignore_index=True)
ate = ate_visit["uplift"]

fig, axes = plt.subplots(3, 4, figsize=(12, 7.5), sharey=True)
for ax, c in zip(axes.flat, FEATURE_COLS):
    h = het[het["feature"] == c]
    ax.axhline(ate * 100, color=INK2, lw=1, ls="--")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.errorbar(h["bin"], h["uplift"] * 100, yerr=[(h["uplift"] - h["lo"]) * 100, (h["hi"] - h["uplift"]) * 100],
                fmt="o-", color=C_T, ms=5, lw=1.5, capsize=2)
    ax.set_title(f"{c}  ({len(h)} bins)")
    ax.set_xticks(h["bin"])
    ax.tick_params(labelsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("visit uplift (pts)")
fig.suptitle("Visit uplift by feature bin (low to high values), 95% CI; dashed = average effect", y=1.01)
fig.tight_layout()
save(fig, "07_uplift_by_feature.png")

spread = het.groupby("feature").agg(bins=("bin", "size"), min_uplift=("uplift", "min"), max_uplift=("uplift", "max"))
spread["range_pts"] = (spread["max_uplift"] - spread["min_uplift"]) * 100
spread.sort_values("range_pts", ascending=False).round(4)
""")

md("""
There is **strong, statistically clear heterogeneity**. In some bins (for example the lowest values
of `f6`, `f8` and `f3`, or the highest values of `f9`) the visit uplift is around 5 points, five times the
average; in large parts of the population it is close to zero. A few features (`f1`, `f4`, `f5`, `f7`,
`f10`, `f11`) are so coarse that quantile bins collapse; they may still matter in combination, which
the models will find.

## 8. Likely to visit is not the same as persuadable

A response model targets users with the highest visit rate. Does a high baseline visit rate
(control group) go with a high uplift?
""")

code("""
het["rate_c_pct"] = het["rate_c"] * 100
het["uplift_pct"] = het["uplift"] * 100
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.scatter(het["rate_c_pct"], het["uplift_pct"], s=het["share"] * 900 + 12, color=C_T, alpha=0.55,
           edgecolor="white", lw=1)
ax.axhline(ate * 100, color=INK2, lw=1, ls="--")
ax.set_xscale("log")
ax.set_xlabel("visit rate without ads (control, %, log scale)")
ax.set_ylabel("visit uplift (pts)")
ax.set_title("Each dot is one feature bin (size = share of users)")
for _, r in het.nlargest(4, "rate_c_pct").iterrows():
    ax.annotate(f"{r['feature']} bin {r['bin']}", (r["rate_c_pct"], r["uplift_pct"]), fontsize=8,
                color=INK2, xytext=(4, -10), textcoords="offset points")
save(fig, "08_response_vs_uplift.png")
r_rel = het[["rate_c", "uplift"]].corr(method="spearman").iloc[0, 1]
rel_lift = (het["uplift"] / het["rate_c"])
print(f"Spearman correlation between baseline visit rate and uplift across bins: {r_rel:.2f}")
print(f"relative lift ranges from {rel_lift.min():.0%} to {rel_lift.max():.0%} across bins")
""")

md("""
An honest and important finding: **across single-feature bins, baseline visit rate and uplift
are strongly correlated** (Spearman about 0.9). Groups that already visit more also gain more
visits in absolute terms. The *relative* lift still varies a lot (from a few percent to about 60%),
and the bins with the highest response are not exactly the bins with the highest uplift.

Consequence: on this dataset a plain **response model may be a strong targeting baseline**. The
uplift model has to earn its place by beating response ranking at the same budget (Step 5 vs
Step 6–7). If the gain is small, we will report that rather than oversell the uplift model. Bins on one
feature are coarse; models combining all 12 features may separate response and uplift better.

## 9. Can we see conversion uplift at the same resolution?
""")

code("""
het_conv = pd.concat([binned_uplift(df, c, "conversion", n_bins=10) for c in ("f3", "f6", "f8", "f9")],
                     ignore_index=True)
het_vis = het[het["feature"].isin(["f3", "f6", "f8", "f9"])]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, h, title in ((axes[0], het_vis, "visit"), (axes[1], het_conv, "conversion")):
    for i, (c, g) in enumerate(h.groupby("feature")):
        ax.errorbar(g["bin"] + i * 0.08, g["uplift"] * 100, yerr=[(g["uplift"] - g["lo"]) * 100, (g["hi"] - g["uplift"]) * 100],
                    fmt="o-", ms=4, lw=1.3, capsize=2, color=[C_T, C_C, C_3, "#6a4ce2"][i], label=c)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_title(f"{title} uplift by bin (pts), 95% CI")
    ax.set_xlabel("bin (low to high)")
axes[0].legend(frameon=False, ncol=4, fontsize=8)
save(fig, "09_visit_vs_conversion_uplift.png")

summary = pd.DataFrame({
    "visit: median uplift/se": [(het["uplift"] / het["se"]).median()],
    "conversion: median uplift/se": [(het_conv["uplift"] / het_conv["se"]).median()],
    "conversion bins with CI excluding 0": [f"{(het_conv['lo'] > 0).sum()} of {len(het_conv)}"],
})
summary.round(2)
""")

md("""
Conversion uplift follows the same pattern as visit uplift, but with much wider intervals relative
to the effect (conversions are 16x rarer). Group-level conversion effects are visible on the full
data, but individual-level conversion uplift will be noisy, and on a 10% sample very noisy.
This supports the Step 1 choice: **rank users by visit uplift; report conversion uplift alongside
and value the policy with both.** Because part of the conversion effect is not explained by visits
(Sec. 5), we will also train a conversion uplift model on the full data in Step 6 and compare its
ranking with the visit model's on conversion Qini.

## 10. Duplicates and overlap
""")

code("""
h = pd.util.hash_pandas_object(df[FEATURE_COLS], index=False)
grp = pd.DataFrame({"h": h.to_numpy(), "t": df["treatment"].to_numpy()}).groupby("h")["t"].agg(["size", "mean"])
dup_groups = grp[grp["size"] > 1]
both_arms = dup_groups[(dup_groups["mean"] > 0) & (dup_groups["mean"] < 1)]
print(f"distinct feature vectors: {len(grp):,} for {len(df):,} users")
print(f"feature vectors shared by 2+ users: {len(dup_groups):,}, covering {dup_groups['size'].sum():,} users "
      f"({dup_groups['size'].sum() / len(df):.1%})")
print(f"  ...of which contain users from both arms: {len(both_arms):,} ({both_arms['size'].sum() / len(df):.1%} of users)")
print(f"largest group of identical users: {grp['size'].max():,}")
""")

md("""
Identical feature vectors are common (coarse anonymised features) and many contain both treated
and control users. They are different people who look the same to the model, so they stay in.
For splitting, this means the same feature vector can appear in train and test; that is not leakage
(outcomes belong to different users), but it does mean evaluation measures how well we rank
*types* of users, which is exactly the targeting use case.

## 11. Decisions for the next steps

| Topic | Decision | Evidence |
|---|---|---|
| Estimand | ITT uplift of being targetable; `exposure` excluded everywhere | Sec. 4: exposed users are a selected group (SMD > 1) |
| Randomisation | Trust the design; add covariate-adjusted ATE as a robustness check in Step 4 | Sec. 3: max SMD ~0.05, treatment AUC just above 0.5, propensity in a narrow band |
| Sampling / splits | Random, stratified by treatment x visit; never by row order | Sec. 2: file is ordered in blocks |
| Primary outcome | `visit` uplift for ranking; conversion uplift modelled on full data and reported alongside | Sec. 5 and 9: conversion uplift is 3x noisier; about half of it is not via extra visits |
| Features | All 12 raw features; no scaling needed for tree models; no engineered features yet | Sec. 6: coarse, correlated, anonymised |
| Heterogeneity | Strong (5x the average in some bins) so uplift modelling is worthwhile | Sec. 7 |
| Baseline | Response model (visit propensity) at the same budget; expected to be strong | Sec. 8: response and uplift correlate (rho ~0.9 across bins) |
| Data size | Develop on the 10% sample (1.4M rows); final models and evaluation on full data | Sec. 9: more data matters for conversion |
""")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    out = PROJECT_ROOT / "notebooks" / "01_eda.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
