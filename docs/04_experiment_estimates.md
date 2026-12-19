# 04 · Experimental Estimates

Code: `src/experiment.py`. Results: `reports/metrics/experiment_estimates.json`,
`reports/figures/10_ate_estimates.png`. Full data, 13,979,592 users.

## Headline
| Outcome | Simple difference (unadjusted) | **AIPW, doubly robust (primary)** | Relative lift (AIPW) |
|---|---|---|---|
| Visit | +1.034 pts (1.006–1.063) | **+0.745 pts (0.720–0.770)** | **+18.4%** (17.7–19.1%) |
| Conversion | +0.115 pts (0.109–0.122) | **+0.095 pts (0.088–0.103)** | **+45.5%** (40.5–50.7%) |

Targeting has a clear, positive average effect on both outcomes (p < 1e-100). But the simple
treatment-vs-control difference **overstates it by about 28% for visits and 17% for conversions**.

## Why the simple difference is too high
Step 2 found a small residual covariate imbalance (max SMD 0.05, treatment predictable with
AUC 0.51). Small per feature, but it lines up with the features that predict visiting:

| | Treated | Control | Gap |
|---|---|---|---|
| Predicted visit rate **without ads** (out-of-fold control model) | 4.091% | 3.819% | **+0.27 pts** |
| Predicted conversion rate without ads | 0.223% | 0.203% | +0.02 pts |

The treated group contains slightly more users who would visit anyway. That gap (+0.27 pts) is
almost exactly the difference between the simple estimate (1.034) and the adjusted ones
(0.745–0.773). The most likely cause is the multi-advertiser construction of the dataset: each
test was randomised, but pooling tests leaves a link between "which test" (partly visible in
the features) and both treatment share and visit rate.

## Robustness: four estimators
| Estimator | Visit | Conversion |
|---|---|---|
| Difference in means | 1.034 | 0.115 |
| Lin (2013) regression adjustment, HC1 SEs | 0.773 (0.748–0.799) | 0.100 (0.094–0.107) |
| IPW (Hajek), cross-fitted propensity | 0.744 (0.713–0.774) | 0.099 (0.092–0.106) |
| AIPW, cross-fitted propensity + outcome models | **0.745 (0.720–0.770)** | **0.095 (0.088–0.103)** |

Three different adjustment methods (linear outcome model, propensity weighting, both
combined with flexible models) agree with each other. After IPW weighting the max |SMD| falls
from 0.049 to 0.0004. The propensity model's out-of-fold AUC is 0.510 and its predictions stay
between 0.77 and 0.97, so **overlap is good** and no weights are extreme.

**Caveat:** adjustment removes imbalance that the 12 features can see. If the hidden test id
also affects outcomes in ways the features don't capture, some bias could remain. The adjusted
estimate is our best estimate, not a guarantee; we say this in the model card.

## What targeting everyone would be worth
Scenario values (not Criteo figures): 50 per conversion, 1 per visit, 0.05 per contact.

| | Unadjusted | **AIPW** |
|---|---|---|
| Incremental value per targeted user | 0.068 | **0.055** |
| Net value per targeted user (after 0.05 cost) | +0.018 (0.014–0.021) | **+0.005 (0.001–0.009)** |
| Cost per incremental conversion | 43 | **52** (49–57) |
| Break-even cost per contact | 0.068 | **0.055** |

Targeting everyone **barely breaks even** under these assumptions. That is the business case
for uplift modelling: spend the budget only on users whose incremental value exceeds the
contact cost.

## Consequences for later steps
1. **Primary ATE = AIPW.** The simple difference is reported as unadjusted.
2. **Uplift models (Step 6)** condition on the features, so they adjust for this imbalance by
   construction. The X-learner uses the cross-fitted propensity, not a constant 0.85.
3. **Uplift evaluation (Step 7)** must not rely on raw treated-vs-control differences inside
   segments alone. We will report Qini/uplift curves both unweighted (standard, comparable with
   the literature) and **propensity-weighted / doubly robust** (primary).
4. **Policy value (Step 9)** uses the doubly robust scores.
5. Step 1's "randomisation checks out" holds for the ratio and the exposure rules, but not for
   perfect covariate balance; the README now says so.

Runtime about 4 minutes on the full data (cross-fitting 2 folds × 5 gradient-boosting models),
memory roughly 3–4 GB (estimated). `python -m src.experiment --sample` runs on the 10% sample in under a minute.
