# Executive Summary: Who Should We Target With Ads?

**Bottom line:** contact only about **1 in 9 users**, the ones the model expects to be
persuaded, and the campaign earns about **7× more net value** than contacting everyone
(~44k vs ~6.5k per million users under our scenario prices). Confirm with a 250,000-user A/B
test before full rollout.

## The question
Ads cost money for every user reached, but most users would behave the same with or without an
ad. Using a randomised experiment of 14 million users (Criteo), we asked: *who changes their
behaviour because of the ad, and how many users should we pay to reach?*

## What we found
1. **Ads work on average, but modestly.** Being eligible for ads raises visits by 18% and
   conversions by 45% (+0.75 and +0.10 percentage points). A raw comparison of the two groups
   overstates the visit effect (+1.03 points) because of a small imbalance in the experiment; we
   corrected for it.
2. **The effect is concentrated.** 13% of users ("persuadables") deliver 87% of all extra visits
   and 89% of extra conversions. Most of the rest would not visit either way; a small group of
   loyal users ("sure things") would visit anyway, so paying for them is wasted.
3. **Contacting everyone barely pays.** At 0.05 per contact and 50 per conversion, blanket
   targeting nets about 6.5k per million users, with a confidence range almost touching zero.
4. **Targeting the top 11–15% nets about 44k per million users** (95% CI roughly 39k–50k).
   Beyond ~15%, each extra contact costs more than it brings in.
5. **The model tells us where to stop.** Our value score is in money units, so the rule
   "contact if expected value > cost" sizes the campaign by itself (11.2% of users), within 1% of
   the best size found with hindsight. A simple "likely buyers" model ranks users about as well in
   money terms, but can't say how many to contact.
6. **The answer depends on prices.** Across nine price scenarios, the best campaign size ranges
   from 7.5% to 30.5% of users, and targeting always beats blanket contact (by 10k–87k per
   million users). Re-run the simulator whenever costs or conversion values change.

## Recommendation
- Adopt the value-score policy: contact users whose expected value exceeds the contact cost,
  capped at 20% of users.
- Run the rollout test in `docs/10_ab_test_plan.md`: 250,000 users split 40% current practice,
  40% new policy, 20% no-ads holdout, for two weeks. It can detect the expected gain with
  80% power.
- Keep a permanent 5% no-ads holdout after rollout to keep measuring true incremental value.

## Caveats
Prices are scenario assumptions, not Criteo figures. Results come from one historical
experiment pooling several advertisers; they need confirmation on current campaigns, which is
what the A/B test is for. Segment labels are statistical estimates, not facts about individuals.

## Tools delivered
- **Campaign simulator (Streamlit):** change prices and budget, see net value, segments and the
  test plan.
- **Scoring API (FastAPI):** returns each user's value score, segment and contact decision.
