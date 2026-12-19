# 07 · Final Uplift Evaluation (test set)

## Pre-registration (written before the test split was scored)
Fixed on 2026-12-19, after Step 6 and before any model was applied to test.

- **Data:** test split, 4,193,878 users, never used for training, tuning or model choice.
  Evaluation scores: AIPW pseudo-outcomes cross-fitted inside test (`src/nuisance.py`).
- **Primary comparison:** visit uplift ranking of the **S-learner** and the **DR-learner**
  against the **response model** (trained on treated users), at equal budgets.
- **Primary metrics (doubly robust):** area above random, uplift@10%, @20%, @30%.
- **Uncertainty:** paired Poisson bootstrap (300 replicates). All models are scored on the same
  resampled users in each replicate, so differences are measured with their own CI.
- **Decision rule:** an uplift model "beats the response baseline" at a budget if the 95% CI of
  the paired difference in uplift@k is entirely above zero. Area is reported the same way.
- **Secondary (reported, not used for the decision):** T- and X-learners; the conversion
  models; standard (unweighted) Qini curves; IPW-only check; net value per 1M users.
- If no uplift model meets the rule, we report that the response model is the better or equal
  targeting policy on this data.

## Results
Code: `src/evaluate_uplift.py`. Results: `reports/metrics/test_evaluation.json`, figures 16–17,
`data/processed/test_scores.parquet`. Test doubly robust ATE: visit +0.734 pts, conversion
+0.098 pts (IPW check: +0.726 / +0.098). Consistent with Step 4.

### Visit (primary), doubly robust, pts per targeted user
| Model | Area above random | Uplift @10% (95% CI) | @20% | @30% | Area, standard Qini | Area, IPW |
|---|---|---|---|---|---|---|
| random | −0.005 | 0.62 | 0.65 | 0.73 | 0.002 | −0.001 |
| response model | 0.298 | 5.03 (4.63–5.42) | 3.32 | 2.30 | 0.351 | 0.294 |
| **S-learner** | **0.312** | **6.03** (5.73–6.37) | **3.40** | 2.31 | 0.373 | 0.309 |
| DR-learner | 0.307 | 5.95 (5.62–6.29) | 3.35 | 2.30 | 0.367 | 0.301 |
| X-learner | 0.311 | 5.93 (5.62–6.23) | 3.36 | 2.33 | 0.378 | 0.311 |
| T-learner | 0.274 | 5.62 (5.29–5.95) | 3.22 | 2.20 | 0.344 | 0.276 |

**Paired difference vs the response model (95% bootstrap CI), pre-registered rule:**
| Model | Area | Uplift @10% | @20% | @30% |
|---|---|---|---|---|
| **S-learner** | **+0.014 (+0.004, +0.026) ✅** | **+0.99 (+0.77, +1.24) ✅** | +0.07 (−0.02, +0.16) | +0.00 (−0.05, +0.05) |
| **DR-learner** | +0.009 (−0.003, +0.023) | **+0.91 (+0.68, +1.16) ✅** | +0.02 (−0.06, +0.11) | −0.01 (−0.06, +0.04) |
| X-learner (secondary) | +0.013 (+0.001, +0.025) ✅ | +0.88 (+0.65, +1.11) ✅ | +0.04 | +0.03 |
| T-learner (secondary) | −0.024 ❌ worse | +0.58 ✅ | −0.10 ❌ | −0.11 ❌ |

### Conversion (secondary)
No uplift model beats the response model at any budget. The S-learner ties it (all CIs include
0); DR-, X- and T-learners are significantly worse on area and uplift@10%.

### Net value per 1M users (scenario values; point estimates)
| Ranking | Target 10% | 20% | 30% |
|---|---|---|---|
| response model, visit score | 41,300 | 43,200 | 39,600 |
| S-learner, visit uplift | 42,600 | 43,000 | 39,000 |
| X-learner, visit uplift | 43,700 | 43,400 | 39,700 |
| **response model, conversion score** | **44,400** | 43,200 | 39,600 |

## Conclusions
1. **The pre-registered success criterion is met for visits.** At a 10% budget the S-learner
   finds +0.99 pts more visit uplift per targeted user than the response model (+20%; paired
   CI +0.77 to +1.24), and also has a larger area above random. The DR-learner beats it at 10%.
   For a 1M-user campaign targeting 100k people, that is about **1,000 more incremental visits**
   (6,030 vs 5,030) from the same contact budget.
2. **The advantage is a tight-budget effect.** At 20–30% of users no uplift model is
   distinguishable from the response model: by then both have captured nearly all the uplift.
3. **For conversions, the response model is as good or better.** The uplift learners do not find
   extra conversions; the extra visits they win are mostly not the ones that convert. The
   T-learner is clearly the weakest learner on both outcomes.
4. **In money terms the winner is not settled yet.** With 50 per conversion dominating the value,
   ranking by conversion probability gives the highest net value at 10% (44,400 vs 42,600 for the
   S-learner). These are point estimates whose differences are likely within noise. Step 9 will
   build a value-based ranking (combining visit and conversion uplift) and compare policies with
   bootstrap CIs.
5. Standard (unweighted) Qini curves tell the same story but run about 20% higher in absolute
   terms, because they do not correct the residual imbalance found in Step 4. The IPW-only check
   agrees with the doubly robust numbers.

Runtime about 17 minutes: about 7 to score the models on 4.2M users and about 5 per outcome
for the bootstrap. `--boot 100` cuts the bootstrap time by two thirds.
