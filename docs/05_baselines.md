# 05 · Response Baselines

Code: `src/uplift_metrics.py` (evaluation toolkit), `src/nuisance.py` (doubly robust scores),
`src/train_baselines.py`. Results: `reports/metrics/baselines.json`, figures 11–13.
Trained on the full train split (7.8M), evaluated on validation (1.96M). Test is untouched.

> **Update (Step 6):** the doubly robust evaluation scores are now cross-fitted inside the
> validation split instead of coming from models fit on train (see `06_uplift_models.md`). The
> response baseline's numbers barely changed (visit uplift @10%: 5.28 → 5.30, area 0.309 → 0.311).

## How targeting is evaluated
No user's own uplift is observed, so ordinary AUC can't say whether a score finds persuadable
users. We rank users by the score, target the top k%, and estimate the **incremental visits /
conversions** in that group:
- **Doubly robust (primary):** average of AIPW pseudo-outcomes in the group. The nuisance models
  (propensity + outcome per arm) were fit on train and applied to validation (cross-fitted
  inside validation since Step 6). This corrects
  the residual imbalance found in Step 4. Validation mean = +0.750 pts visit, which matches the
  Step 4 AIPW estimate.
- **Standard (naive):** treated rate − control rate in the group, as in most uplift papers.
- **Area above random:** area between the uplift curve and the random-targeting diagonal
  (Qini-style; incremental outcomes per user). Bootstrap CIs come in Step 7.

## Baselines
| Baseline | What it is |
|---|---|
| random | target users at random |
| response model (treated users) | LightGBM P(outcome \| x) trained on treated users: "who responds to our campaign" |
| response model (all users) | LightGBM P(outcome \| x) on everyone, ignoring treatment |

## Results (validation)
**As classifiers** they are excellent and well calibrated (fig. 11): visit AUC 0.947, conversion
AUC 0.958. The two versions are practically identical.

**As targeting policies (doubly robust, pts per targeted user, 95% CI):**
| Score | Area (visit) | Visit uplift @10% | @20% | @30% | Share of all incremental visits @10 / 20 / 30% |
|---|---|---|---|---|---|
| random | −0.006 | 0.68 | 0.73 | 0.73 | 9% / 19% / 29% |
| response (treated) | **+0.309** | **5.28** (4.71–5.84) | 3.39 | 2.41 | **70% / 90% / 96%** |
| response (all) | +0.308 | 5.24 (4.67–5.80) | 3.38 | 2.41 | 70% / 90% / 97% |

| Score | Area (conversion) | Conversion uplift @10% | @20% | @30% |
|---|---|---|---|---|
| random | +0.003 | 0.094 | 0.106 | 0.103 |
| response (treated) | **+0.045** | **0.87** (0.70–1.04) | 0.48 | 0.32 |
| response (all) | +0.045 | 0.85 | 0.47 | 0.33 |

**Net value per 1M eligible users** (scenario values 50 / conversion, 1 / visit, 0.05 / contact; DR):
| Ranking | Target 10% | 20% | 30% | Everyone (Step 4) |
|---|---|---|---|---|
| random | 1,400 | 3,000 | 5,100 | ~5,200 |
| response (treated, visit score) | 41,700 | **44,100** | 41,400 | |
| response (treated, conversion score) | **44,400** | 44,300 | 40,700 | |

## Is high response the same as high uplift?
**Mostly, on this dataset, but not completely** (fig. 13):
- Uplift is concentrated where users already visit: the top 10% by response score holds 70% of
  all incremental visits. Users with a near-zero baseline can't be persuaded much either. So
  a response model is a **strong** baseline here, much stronger than random targeting.
- At the very top they come apart. The top 5% of responders visit 46% of the time **without
  ads**, and targeting adds 6.5 pts, a relative lift of only 14%. In the next slices the relative
  lift rises to 26–33%. Inside the top 1% (72% baseline) the uplift no longer rises with the
  response score. Many of the highest-scoring users are **"sure things"**: paying to reach them
  buys little.
- So the remaining room for an uplift model is in **re-ordering users within the top 10–30%**:
  swapping sure things for persuadables with a lower baseline but similar or higher uplift. This
  is the bar for Step 6: beat about 5.3 pts @10% and an area of 0.309 (visit).

## Notes
- The response model's **net value peaks at about 10–20% of users**. Beyond that, extra contacts
  cost more than they bring in, which previews the budget analysis in Step 9.
- Runtime: nuisance models about 5 min, baselines about 5 min on the full train split.
