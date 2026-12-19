# 10 · A/B Test Plan: Rolling Out the Targeting Policy

Code: `src/ab_test.py` (sample size, analysis, SRM check). Interactive version: the
**A/B test plan** tab of the app. Numbers below use the base scenario (50 per conversion,
1 per visit, 0.05 per contact).

## Why test again?
Steps 7–9 estimated policy value on a held-out slice of a *past* experiment. A rollout test
checks three things that data cannot: the effect still holds today (new ads, new season, new
advertisers), the scoring pipeline works end to end in production, and the money assumptions
(value per conversion, cost per contact) are about right.

## Hypothesis
Contacting only users whose value score exceeds the contact cost (≈11% of users, capped at 20%)
earns more net value per user than current practice.

- **H0:** net value per user, B − A = 0. **H1:** B − A ≠ 0 (two-sided, α = 0.05, power 80%).

## Design
| Arm | Share of users | Treatment |
|---|---|---|
| A: current practice | 40% | the incumbent policy (assumed here: contact everyone) |
| B: new policy | 40% | contact if value score > cost, at most 20% of the arm |
| H: no-ads holdout | 20% | no ads; measures each arm's absolute incremental value |

- **Unit:** user, randomised by a salted hash of the user id (stable across sessions, no
  cross-arm contamination). Scores are computed for every user in every arm; only B acts on them.
- **Why this works without uplift models:** users that a policy does not target see no ads in
  either arm, so the difference in mean outcome per user between A and B *is* the difference in
  policy value. The analysis is a plain difference in means.

## Metrics
| Type | Metric | Decision use |
|---|---|---|
| Primary | Net value per user = 50 × conversions + 1 × visits − 0.05 × contacts | ship / don't ship |
| Secondary | Incremental conversions and visits per user vs holdout; ROI; cost per incremental conversion | explain the result |
| Guardrails | Sample ratio mismatch (χ², p < 0.001 = stop); conversion rate in B not significantly below A; contacts within budget; complaint / unsubscribe rate | stop or investigate |
| Model health | Feature drift (PSI) of scored users vs training; predicted vs measured uplift by value-score decile | retrain trigger |

## Sample size
Per-user standard deviation of the outcome value, from the experiment's treated arm:
√(50² × 0.309% + 1² × 4.85%) ≈ **2.79**.

| Comparison | Expected difference per user (per 1M users) | Users needed per arm |
|---|---|---|
| B vs contact everyone | +0.0378 (+37.8k) | **85,519** |
| B vs contact nobody | +0.0443 (+44.3k) | 62,140 |
| B vs response model (conversion), same share | −0.0002 (tied) | impractical (~3.6 billion) |
| Holdout vs B (absolute value of B, ratio 1:2) | +0.0443 | ~46,700 holdout + 93,400 in B |

**Plan: 250,000 users (40 / 40 / 20)**, which covers both the B − A comparison and the
holdout read. At 1M users per arm the smallest detectable gain would be ~11k per 1M users.

The value score and the conversion-response ranking are tied in money (Step 9), so testing one
against the other would need billions of users. Choose between them on operational
grounds (the value score also gives the stopping rule); test against what is actually used today.

## Duration and running rules
- Run for at least one full weekly cycle (2 weeks recommended) even if the sample size is reached
  earlier, to cover day-of-week effects; conversions can lag visits, so keep a 7-day attribution
  window after the last contact.
- Fix the sample size and the analysis in advance (this document). No peeking-based stopping;
  if interim looks are needed, use a sequential method (e.g. O'Brien–Fleming boundaries).
- Freeze the models and the prices for the duration of the test.

## Analysis
```python
from src.ab_test import analyze
result = analyze(df, value_per_conversion=50, value_per_visit=1, cost=0.05,
                 expected_share={"A": 0.4, "B": 0.4, "H": 0.2})
# result["b_minus_a"] -> diff, 95% CI, p-value; result["srm"]; result["b_minus_holdout"]
```
`df` has one row per user: `arm`, `contacted`, `visit`, `conversion`.

## Decision rule
| Outcome | Action |
|---|---|
| SRM check fails | stop, fix the assignment, restart |
| B − A CI above 0 and guardrails fine | roll out B; keep a 5% permanent no-ads holdout for monitoring |
| CI includes 0 | do not roll out on value grounds; check prices and model drift |
| B − A significantly below 0, or a guardrail breached | stop B, investigate |

## Risks
- **Interference:** ad auctions or budgets shared between arms could leak effects (B spends
  less, so A may win cheaper impressions). Split the budget per arm.
- **Novelty / fatigue:** a 2-week test may not show long-run fatigue from repeated contact.
- **Price assumptions:** if the real value per conversion differs, re-run `python -m src.policy`
  and the simulator before the test, not after.
