# 08 · Customer Segments

Code: `src/segments.py`. Results: `reports/metrics/segments.json`, figures 18–19,
`data/processed/test_segments.parquet`. Thresholds fixed on validation; results on test.

> **Labels are model-based estimates, not facts about individuals.** Each user is observed
> either with or without ads, never both, so nobody's segment can be verified. What *can* be
> checked is whether a group's measured average uplift matches its label.

## Rules (S-learner, visit)
For each user the S-learner gives a **baseline** (visit probability without ads) and an
**uplift** (extra visit probability with ads).

| Segment | Rule | Action |
|---|---|---|
| Persuadables | uplift ≥ 1 pt | target |
| Sleeping dogs | uplift < −0.2 pt | avoid |
| Sure things | baseline ≥ 10% and uplift between −0.2 and 1 pt | don't pay for them |
| Lost causes | everyone else: baseline < 10%, uplift between −0.2 and 1 pt | don't pay for them |

Segments are defined by **absolute** uplift because that is what pays for the contact. A user
with a 50% baseline and +6 pts uplift is worth targeting even though most of their visits would
happen anyway; they are labelled persuadable.

## Results on test (4.19M users; measured = doubly robust, 95% CI)
| Segment | Users | Baseline | Predicted uplift | **Measured uplift** | Share of incremental visits | Share of incremental conversions |
|---|---|---|---|---|---|---|
| Persuadables | 13.0% | 20.2% | +4.91 pts | **+4.90** (4.61–5.18) | **87%** | **89%** |
| Sure things | 2.6% | 28.1% | +0.40 | +0.41 (−0.28–1.10) | 1% | 1% |
| Lost causes | 83.7% | 0.6% | +0.11 | +0.10 (0.08–0.13) | 12% | 7% |
| Sleeping dogs | 0.6% | 31.9% | −0.53 | −0.22 (−1.68–1.24) | ~0% | 2% |

- **Persuadables are real:** 13% of users hold 87% of the incremental visits and 89% of the
  incremental conversions, and their measured uplift matches the prediction almost exactly.
- **Sure things are real:** they visit 28% of the time without ads and targeting adds nothing
  measurable. Paying to reach them is wasted.
- **Lost causes are mostly real:** 84% of users with a 0.6% baseline. Their uplift is small but
  not zero (+0.10 pts). Summed over so many people it is 12% of all incremental visits, but per
  contact it is far below the contact cost (Step 9 quantifies this).
- **Sleeping dogs are not supported by the data.** The model predicts −0.5 pts for 0.6% of
  users, but the measured effect is −0.2 pts with a CI from −1.7 to +1.2, and their measured
  *conversion* uplift is positive (+0.07 to +0.70 pts). We have **no evidence that ads hurt
  anyone** here. The label is kept as a model output but should not drive decisions.

**Expected composition of the whole population** (each user's probabilities of being each type
under the model, averaged): 0.74% persuadable, 4.06% sure thing, 95.2% lost cause, ~0% sleeping
dog. Even the "persuadables" segment is, on average, only about 5% truly persuadable per
person; the segment is a group with a *high rate* of persuadable users, not a list of them.

## Profiles
The segments differ strongly on the features (|SMD| > 1 on f3, f8, f9 for persuadables), but the
features are anonymised, so we can't say *who* these people are in business terms. Persuadables
and sure things look alike on most features (both high-activity users) and differ mainly on how
much the model thinks ads move them.

## Who does a 10% uplift policy leave out?
Coverage check over deciles of baseline activity and bins of the four most heterogeneous
features: share targeted, and measured uplift among users **not** targeted. A group is flagged
"under-served" if under half the budget share is targeted *and* the excluded users still show
uplift of at least 0.5 pts with confidence.
- **No group is flagged.** The policy targets nobody in the bottom six baseline deciles, but the
  uplift there is at most 0.14 pts: excluding them is the right call, not a blind spot.
- In the **highest baseline decile** the policy deliberately skips 39% of users. Their measured
  uplift is 0.42 pts (CI −0.16 to 1.01) vs 7.3 pts for the ones it targets. These are the sure
  things the response model would have paid for.
- There are no demographic attributes in this dataset, so a fairness review on protected
  groups is not possible; a real deployment must repeat this check on such attributes.

Runtime about 1 minute.
