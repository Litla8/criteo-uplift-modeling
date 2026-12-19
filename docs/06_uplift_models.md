# 06 · Uplift Models

Code: `src/uplift_models.py` (learners), `src/train_uplift.py` (training + validation
comparison), `src/nuisance.py` (evaluation scores). Results: `reports/metrics/uplift_models.json`,
figures 14–15. All models trained on the full train split (7.8M users), compared on validation
(1.96M). Test is still untouched.

## Learners (all on LightGBM)
| Learner | Idea | Notes |
|---|---|---|
| S-learner | one model f(x, t); uplift = f(x,1) − f(x,0) | simple; can shrink effects toward 0 |
| T-learner | one model per arm; uplift = μ₁(x) − μ₀(x) | difference of two noisy models |
| X-learner | T-learner, then model the imputed effects in each arm, blend with propensity e(x) | uses the **estimated** propensity (Step 4), not 0.85 |
| DR-learner | regress cross-fitted AIPW pseudo-outcomes on x | doubly robust; noisier with rare outcomes |

Early stopping uses a 10% slice of train, never validation. Hyperparameters are sensible
defaults (large leaves, shrinkage for the small uplift signal); no search was run, to avoid
overfitting validation with many comparisons.

## A change to the evaluation (affects Step 5 numbers slightly)
In Step 5 the doubly robust scores came from nuisance models fit on train. Because the uplift
learners are also fit on train, a T-learner (which *is* μ₁ − μ₀) would share their fitting noise
and look better than it is. The evaluation nuisances are now **cross-fitted inside validation**
(2 folds), so they share nothing with any candidate. An IPW-only score (no outcome models) is
reported as a second check. Nuisance quality on validation: propensity AUC 0.508 (range
0.77–0.95), outcome-model AUCs 0.943–0.950, predicted means match observed rates.
The response baseline's numbers barely moved (visit @10%: 5.28 → 5.30).

## Results on validation (doubly robust; pts per targeted user)
**Visit (primary outcome)**
| Model | Area above random | Uplift @10% (95% CI) | @20% | @30% | Area (IPW check) |
|---|---|---|---|---|---|
| random | −0.009 | 0.65 | 0.71 | 0.72 | −0.001 |
| response model (baseline) | 0.311 | 5.30 (4.72–5.87) | 3.41 | 2.43 | 0.295 |
| **S-learner** | **0.320** | **6.23** (5.73–6.74) | **3.48** | 2.39 | 0.310 |
| T-learner | 0.296 | 5.97 (5.47–6.48) | 3.39 | 2.32 | 0.295 |
| X-learner | 0.311 | 5.98 (5.47–6.49) | 3.46 | 2.36 | 0.296 |
| **DR-learner** | 0.319 | 6.11 (5.60–6.61) | 3.40 | 2.37 | **0.311** |

**Conversion**
| Model | Area | Uplift @10% | @20% | @30% |
|---|---|---|---|---|
| response model (baseline) | 0.045 | 0.87 (0.70–1.04) | 0.48 | 0.33 |
| S-learner | 0.045 | 0.86 | 0.47 | 0.33 |
| T-learner | 0.024 | 0.68 | 0.36 | 0.25 |
| X-learner | 0.039 | 0.83 | 0.44 | 0.30 |
| DR-learner | 0.045 | 0.85 | 0.46 | 0.32 |

**Net value per 1M users (scenario values; ranked by each visit model)**
| Model | Target 10% | 20% | 30% |
|---|---|---|---|
| response model | 41,700 | 44,100 | 41,500 |
| S-learner | 42,900 | 42,700 | 39,600 |
| DR-learner | **45,000** | **44,400** | 40,500 |

## What this means
- **Visit: the uplift models beat the response baseline at tight budgets.** In the top 10%, the
  S-learner finds 6.2 pts of uplift vs 5.3 for the response model (about +18%), and every learner
  is above the baseline there (fig. 14). This is the "sure things" effect from Step 5: uplift
  models drop some high-baseline users who would visit anyway. By 20–30% of users the curves
  converge, because almost all the uplift has been captured by then.
- The gain in **area** is small (0.320 vs 0.311) and the @10% intervals overlap. Step 7 will test
  the difference properly on the untouched test split, with a **paired** bootstrap (both models
  scored on the same users, which is much tighter than comparing separate CIs).
- **Conversion: no uplift model beats the response model.** S- and DR-learners tie it; T- and
  X-learners are worse. With 0.3% conversions and a 0.1-pt effect, the extra flexibility mostly
  fits noise. This matches the Step 2 decision to rank by visit uplift.
- **Calibration (fig. 15):** S-, X- and DR-learner visit predictions match the measured uplift by
  decile. The T-learner overstates its top decile (6.8 predicted vs 6.0 measured) and predicts
  negative uplift (−0.6 pts) for a decile whose measured uplift is +0.35: the difference of two
  noisy models produces spurious extremes. All learners' average prediction is within 0.02 pts
  of the doubly robust ATE (0.755).
- Rankings are related but not the same: Spearman correlation with the response score is 0.87
  (S), 0.85 (DR), 0.81 (X), 0.61 (T).

## Carried to Step 7 (test set)
**S-learner (visit)** and **DR-learner (visit)** as the uplift candidates, the **response model**
as the baseline, plus the conversion versions for the business view.

Runtime about 17 minutes on the full train split (visit ~9 min, conversion ~7 min), plus about
5 minutes for `src.nuisance`.
