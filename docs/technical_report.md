# Technical Report: Uplift Modelling and Campaign Policy on Criteo Uplift v2.1

Step-by-step write-ups are in `docs/01`–`docs/10`; this report ties them together.

## 1. Problem and estimand
Decide which users to contact with display ads, and how many, to maximise net value
(value of incremental visits and conversions minus contact cost). Estimand: conditional
average treatment effect of **assignment** (ITT), τ(x) = E[Y(1) − Y(0) | X = x], for visit (primary
modelling outcome) and conversion (business outcome). Exposure is post-treatment and selected
(treated-unexposed users visit less than control), so it is used only for audits.

## 2. Data and experiment audit (Steps 1–2)
13,979,592 rows, 12 float features, treated share 0.8500001 (SRM p = 0.999), no control user
exposed, conversion implies visit. The CSV is ordered in blocks of treated / control rows (pooled
advertiser tests), so nothing is sampled or split by position. 11.8% exact duplicate rows (kept).
Covariate balance is good but not perfect: max SMD 0.049 (65× the chance SD at this n), treatment
predictable with AUC 0.508. Strong heterogeneity in binned uplift (≈0 to 6 pts by f3/f6/f8/f9);
response and uplift correlated across bins (ρ 0.89), anticipating a strong response baseline.

## 3. Splits (Step 3)
Stratified by treatment × visit × conversion: train 7.83M (56%), validation 1.96M (14%), test
4.19M (30%), seed 42. 10% dev subsets for iteration. The model-input contract raises
`LeakageError` on post-treatment columns or row ids. Test touched once (Step 7 onwards).

## 4. Average effects (Step 4)
| Estimator | Visit (pts) | Conversion (pts) |
|---|---|---|
| Difference in means | +1.034 | +0.115 |
| Lin (HC1) | +0.773 | n/a |
| IPW (Hájek) | +0.744 | n/a |
| **AIPW (2-fold cross-fitted, primary)** | **+0.745 (+18.4%)** | **+0.095 (+45.5%)** |

The adjusted estimates are lower because the treated group has a higher prognostic score (+0.27
pts expected visit rate without ads). Blanket targeting nets +0.005 per user under scenario
prices.

## 5. Evaluation framework (Step 5)
Doubly robust pseudo-outcomes ψ = μ₁ − μ₀ + t(y − μ₁)/e − (1 − t)(y − μ₀)/(1 − e), with LightGBM
nuisances **cross-fitted inside each evaluation split** (2 folds) so evaluation noise is not shared
with any learner; an IPW-only version is a check. Metrics: DR uplift curve, area above random,
uplift@10/20/30%, net value per 1M users; paired Poisson bootstrap (300) for differences.
Baselines: random; response models P(y | x, treated) and P(y | x).

## 6. Uplift models (Step 6)
S-, T-, X- (estimated propensity) and DR-learners on LightGBM, early stopping on an inner split,
adaptive leaf size. On validation the S- and DR-learners led for visits; nothing beat the
response model for conversions; the T-learner was miscalibrated.

## 7. Test evaluation (Step 7, pre-registered in `docs/07`)
Visit: S-learner uplift@10% 6.03 vs response 5.03 pts, paired diff **+0.99 (+0.77, +1.24)**; area
+0.014 (+0.004, +0.026). DR-learner beats the response model at 10% only. No differences at
20–30%. Conversion: no learner beats the response model. Test DR ATE: visit 0.734, conversion
0.098 pts.

## 8. Segments (Step 8)
S-learner baseline μ₀ and uplift τ: persuadable τ ≥ 1 pt; sleeping dog τ < −0.2 pt; sure thing
μ₀ ≥ 10%; else lost cause. Test: persuadables 13.0% of users, measured +4.90 pts (4.61–5.18),
87% of incremental visits, 89% of conversions; sure things 2.6%, +0.41 (CI includes 0); lost
causes 83.7%, +0.10; sleeping dogs not supported (CI −1.68 to +1.24). Coverage check: no
under-served feature bins.

## 9. Policy (Step 9)
Value score v(x) = 50 τ̂_conv(x) + 1 τ̂_visit(x) (DR-learner, chosen on validation). Test, per
1M users: contact everyone 6,539; response-conversion top 10% 44,388; value score top 10%
44,031 (paired diff −312, CI −1,561 to +895); **break-even rule v(x) > 0.05: 11.2% contacted,
44,456 (39,172–49,522)**; response-visit top 10% significantly worse (−3,189). The value score
underestimates its level (top 20%: 33.6k predicted vs 42.6k measured). Sensitivity over
3 × 3 prices: best share 7.5–30.5%, gain over contacting everyone 10k–87k; the rule fails at
(100, 0.02), hence a 20% cap.

## 10. Deployment (Step 10)
- `src/scoring.py`: `UpliftScorer` → baseline, uplifts, value score, segment, contact flag.
- `src/simulator.py`: test users binned (1,000 bins × 18 rankings) with sums of ψ and their
  squares and cross-product, so any price / budget scenario is exact at 0.1% resolution with a
  closed-form Poisson-bootstrap CI. Reproduces the Step 9 numbers (e.g. response-conversion @10%
  44,388).
- `app/dashboard.py` (Streamlit): campaign simulator, segments, user scoring with drift check,
  A/B sample-size planner. `app/api.py` (FastAPI): `/score`, `/policy`, `/health`, `/model-info`.
- `src/monitoring.py`: input validation, PSI drift, JSON-lines logs. `src/ab_test.py`: sample
  size, MDE, SRM, analysis. Docker image + compose; demo bundle (5.8 MB) for Streamlit Cloud.
- Rollout test: 250k users, 40/40/20 (current / new / no-ads), 2 weeks (`docs/10`).

## 11. Lessons
1. Check the experiment before modelling: small imbalance moved the visit ATE by 28%.
2. Evaluate with cross-fitted DR scores inside the evaluation split; train-fitted nuisances
   favour learners that share their errors.
3. A response model is a strong baseline when response and uplift are correlated; uplift models
   win where it matters least for money here (visits, top 10%).
4. Optimise for the outcome that pays: ranking by visits loses significant money.
5. Money-unit scores give a stopping rule, which is often worth more than a better ranking.
6. Tree models on features with mass points are sensitive to input rounding.

## Reproduce
`.\run_pipeline.ps1` (about 75 minutes on a laptop), then `streamlit run app/dashboard.py`.
