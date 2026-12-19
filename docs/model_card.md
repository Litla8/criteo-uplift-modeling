# Model Card: Campaign Targeting Uplift Models (Criteo)

| | |
|---|---|
| **Models** | LightGBM meta-learners: S-learner (visit), DR-learner (visit, conversion) |
| **Artifacts** | `models/uplift_s_learner_visit.joblib`, `uplift_dr_learner_visit.joblib`, `uplift_dr_learner_conversion.joblib` (+ `reference.json`, `policy_aggregates.parquet`) |
| **Outputs per user** | baseline visit probability without ads; visit uplift; conversion uplift; **value score** = 50 × conversion uplift + 1 × visit uplift (money units); segment; contact yes/no |
| **Decision rule** | contact if value score > cost per contact, capped at 20% of users |
| **Intended use** | Ranking users for display-ad targeting and sizing a campaign, as decision support for marketing analysts, followed by a rollout A/B test (`docs/10_ab_test_plan.md`) |
| **Not intended for** | Decisions about individuals with legal or similarly significant effects; pricing; credit; any use outside the advertiser mix and ad format of the training experiment without re-validation |

## Data
Criteo Uplift Prediction Dataset v2.1 (CC BY-NC-SA 4.0): 13,979,592 users from randomised
incrementality tests, 85% treated (eligible for ads) / 15% control. 12 anonymised, pre-treatment
features (f0–f11). Outcomes: visit (4.70% overall), conversion (0.29%). `exposure` is
post-treatment and selected, so it is never a model input (enforced in `src/datasets.py`).
Split: stratified train 56% / validation 14% / test 30% (4.19M, used once, pre-registered).

## What is estimated
The **intention-to-treat uplift**: the effect of being *eligible* for the campaign, not of seeing
an ad. Average effect on test (doubly robust): visit +0.73 pts (+18%), conversion +0.098 pts (+45%).

## Performance (test set, doubly robust, pre-registered)
| Metric | S-learner (visit) | DR-learner (visit) | Response model baseline |
|---|---|---|---|
| Visit uplift among top 10% (pts) | **6.03** (5.73–6.37) | 5.95 (5.62–6.29) | 5.03 (4.63–5.42) |
| Paired difference vs response @10% | **+0.99** (+0.77, +1.24) | +0.91 (+0.68, +1.16) | |
| Area above random | 0.312 | 0.307 | 0.298 |
| @20% / @30% | no difference from the response model | | |
| Conversion uplift | no uplift model beats the response model | | |

Policy value per 1M users (50 / conversion, 1 / visit, 0.05 / contact):
value-score break-even rule (11.2% contacted) **44,456** (95% CI 39,172–49,522) vs contacting
everyone 6,539. Tied with ranking by the conversion response model at every budget (diff at 10%:
−312, CI −1,561 to +895).

**Calibration:** the value score underestimates the measured value of its top users
(top 20%: 33.6k predicted vs 42.6k measured per 1M), so the break-even rule stops a little early.
The T-learner (not deployed) was badly calibrated.

## Segments (S-learner; measured on test)
Persuadables (uplift ≥ 1 pt) are 13% of users and 87% of incremental visits (measured +4.90 pts).
Sure things (2.6%) and lost causes (83.7%) gain little. Sleeping dogs (0.6% labelled) are not
supported by the data. Labels are model-based estimates; no individual's label can be verified.

## Fairness and coverage
Features are anonymised, so protected attributes cannot be audited directly. A coverage check
(Step 8) looked for feature bins that a 10% policy skips although they benefit: none found. The
top baseline decile is 39% skipped by design (sure things). Users the model skips still get no
worse treatment than the control group did in the experiment.

## Limitations and risks
- **One experiment, one period.** Pooled tests from several advertisers, subsampled to 85%
  treated; small covariate imbalance (max SMD 0.049) handled with doubly robust estimation. The
  effects may not transfer to other advertisers, creatives or seasons.
- **Money values are assumptions.** The best campaign size moves from 7.5% to 30.5% across the
  sensitivity grid. Re-run the simulator when prices change.
- **Break-even rule fails when contacts are very cheap relative to conversions**
  (100 / conversion, 0.02 / contact: it would contact 99.6%). Hence the 20% cap.
- **Numerical precision matters.** Features have mass points near tree split thresholds:
  rounding inputs to 6 significant digits changed 5 points of the persuadable share on a sample.
  Pass features at full float32 precision.
- **Uplift ≠ individual effect.** Scores are conditional averages for users like this one.
- **Duplicates.** 11.8% of rows are exact duplicates (kept, as in the published dataset).

## Monitoring
Input validation on every API call (missing / non-numeric / infinite features rejected; values
outside the training range flagged). Feature drift by PSI against the training profile (warn 0.10,
alert 0.25). Keep a permanent 5% no-ads holdout after rollout; compare predicted vs measured uplift
by value-score decile monthly. Retrain when PSI ≥ 0.25 on any top feature (f3, f6, f8, f9), when
measured top-decile uplift falls outside the predicted CI two months running, or when the
advertiser mix changes.

## Version
Trained 2026-12-19, seed 42, LightGBM 4.7, scikit-learn 1.10, config `configs/config.yaml`.
