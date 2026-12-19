# 09 · Campaign Policy Optimisation

Code: `src/policy.py`. Results: `reports/metrics/policy.json`, figures 20–21.
Learner choice made on validation; every number below is from the untouched test set
(4.19M users), scaled to **1M users**.

## Question
Steps 6–8 ranked users. This step turns a ranking into a decision: **who do we contact, how
many, and what is it worth?**

## Money model (scenario values from `configs/config.yaml`)
| Item | Value |
|---|---|
| Value of one incremental conversion | 50 |
| Value of one incremental visit | 1 |
| Cost per contact (ad impression budget) | 0.05 |

Net value of a policy = 50 × incremental conversions + 1 × incremental visits − 0.05 × contacts.
Incremental outcomes are measured with doubly robust scores (cross-fitted inside test), so a
policy is credited only with visits and conversions the ads actually caused.

## The value score
A single score per user that is already in money units:

    value_score = 50 × predicted conversion uplift + 1 × predicted visit uplift

Rule: contact a user when `value_score > cost per contact`. On validation the DR-learner
version (best net 45,111 at 14% targeted) edged the S-learner version (45,036 at 13%), so the
DR-learner was used. The difference is negligible.

## Policies compared on test (per 1M users)
| Policy | Share contacted | Incr. visits | Incr. conversions | **Net value** (95% CI) | ROI | Difference vs response-conversion (95% CI) |
|---|---|---|---|---|---|---|
| Contact everyone | 100% | 7,345 | 984 | **6,539** (642 to 12,684) | 0.13 | |
| Random 10% | 10% | 621 | 129 | 2,062 | 0.41 | −42,389 |
| Response model (visit) top 10% | 10% | 5,028 | 826 | 41,331 | 8.3 | **−3,189 (−4,714 to −1,573)** |
| **Response model (conversion) top 10%** | 10% | 5,446 | 879 | **44,388** (39,300 to 49,710) | 8.9 | reference |
| Visit uplift (S-learner) top 10% | 10% | 6,032 | 832 | 42,637 | 8.5 | −1,709 (−4,336 to +1,324) |
| Value score top 10% | 10% | 5,741 | 866 | 44,031 | 8.8 | −312 (−1,561 to +895) |
| Value score top 20% | 20% | 6,631 | 920 | 42,620 | 4.3 | −530 (−1,919 to +728) |
| Value score top 30% | 30% | 6,952 | 944 | 39,156 | 2.6 | −480 (−1,457 to +634) |
| **Value score > cost (break-even rule)** | **11.2%** | 5,927 | 882 | **44,456** (39,172 to 49,522) | 8.0 | |
| Value score > 1.5 × cost | 8.0% | 5,265 | 830 | 42,776 | 10.7 | |

Best budget for each ranking, found by scanning the test curve (figure 20, upper bound because
it is picked on test): response-conversion 15% → 44,995; value score 13% → 44,628; visit uplift
16% → 44,434; response-visit 17% → 43,698.

![Net value by budget](../reports/figures/20_policy_net_value.png)

## What this says
1. **The big decision is how many to contact, not which model.** Contacting the top ~10–15%
   earns about **44k per 1M users, roughly 7× contacting everyone (6.5k)**. Past ~15% each extra
   contact costs more than the visits and conversions it adds; at 30% net value is already
   down ~5k.
2. **The value-based rankings are statistically tied.** The value score and the
   conversion-response model are within ±1.6k of each other at every budget, and every CI
   includes zero. The Step 7 win of the visit-uplift model in *visits* does not turn into a
   win in *money*, because conversions carry most of the value (50 vs 1) and no model beat the
   response model on conversions.
3. **What the outcome is matters more than the model.** Ranking by *visit* response is
   significantly worse than ranking by *conversion* response at 10% (−3.2k). Optimise for the
   outcome that pays.
4. **Where the uplift approach earns its place: knowing where to stop.** The value score is
   in money units, so the rule "contact if value score > cost" sizes the campaign by itself
   (11.2%) and lands within 200 of the best budget found with hindsight. A response score has
   no such threshold: picking its budget needs an experiment or a guess.
5. **The value score is conservative on level.** For the top 20% it predicts 33.6k net value;
   measured is 42.6k. The model underestimates uplift for the best users, so the break-even
   rule tends to stop a little early rather than overspend.

## Sensitivity to the business assumptions
Value score ranking; "rule" = contact if value score > cost.

| Value / conversion | Cost / contact | Best share | Best net value | Contact everyone | Gain vs everyone | Rule's share |
|---|---|---|---|---|---|---|
| 25 | 0.02 | 16.0% | 26,320 | 11,942 | 14,378 | 16.8% |
| 25 | 0.05 | 8.5% | 22,644 | −18,058 | 40,702 | 8.1% |
| 25 | 0.10 | 7.5% | 18,699 | −68,058 | 86,757 | 5.2% |
| 50 | 0.02 | 18.5% | 48,869 | 36,539 | 12,330 | 31.5% |
| **50** | **0.05** | **13.0%** | **44,628** | **6,539** | **38,089** | **11.2%** |
| 50 | 0.10 | 9.5% | 39,199 | −43,461 | 82,660 | 6.7% |
| 100 | 0.02 | 30.5% | 95,500 | 85,734 | 9,766 | 99.6% ⚠ |
| 100 | 0.05 | 20.0% | 88,994 | 55,734 | 33,260 | 19.4% |
| 100 | 0.10 | 11.5% | 82,380 | 5,734 | 76,646 | 9.6% |

![Sensitivity](../reports/figures/21_policy_sensitivity.png)

- Targeting beats contacting everyone in every scenario (by 10k to 87k per 1M users). The
  higher the contact cost, the more targeting matters.
- The best share moves from 7.5% to 30.5%, so **the budget must be re-derived when prices
  change**; a fixed "top 10%" rule would leave money on the table.
- The break-even rule follows the best share closely in 7 of 9 scenarios. It breaks down when
  contacts are very cheap relative to conversions (100 / 0.02): tiny predicted uplifts then
  clear the bar and it would contact almost everyone. In that regime use a budget cap or a
  higher threshold (for example 1.5 × cost).

## Recommendation
- **Rank by value score (or conversion response: they are equivalent in money), and contact
  users whose value score exceeds the contact cost.** Under the base scenario that is ~11% of
  users and ~44k net value per 1M users (95% CI 39k–50k), against 6.5k for contacting everyone.
- Cap the campaign at ~20% of users as a guard against the low-cost failure mode.
- Re-run `python -m src.policy` with new values in `configs/config.yaml` whenever the price
  per contact or value per conversion changes.
- Confirm the policy with a holdout test before full rollout (A/B plan in Step 10).

## Caveats
- Money values are scenario assumptions, not Criteo figures.
- Best budgets above are chosen on test and are slightly optimistic; the break-even rule and
  the fixed 10/20/30% budgets are not.
- Results assume future campaigns look like this experiment (same advertisers' mix, same ad
  format). Uplift models drift; monitor measured uplift on a small random control group.
