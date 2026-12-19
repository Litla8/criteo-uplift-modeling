# 01 · Problem Brief: Who should we target with advertising?

## 1. The decision
A performance-marketing team has a fixed budget for an online ad campaign. It can pay to
target some users and must decide **which users to target**.

The question is **not** "who is likely to visit or buy?" Many likely buyers would buy
anyway, so paying to reach them wastes money. The question is:

> **Who is more likely to visit or convert *because* we target them?**

That incremental effect is the **uplift**. The system ranks users by estimated uplift and
recommends whom to target under a budget. It is **advisory**: a marketing manager sets the
budget and approves the campaign. Before any real-world claim, the policy must be checked in
a new randomised test (Step 10).

## 2. Users
| User | What they need |
|---|---|
| Campaign manager | How many users to target for a given budget, and the expected incremental visits, conversions and net value |
| Marketing analyst | Uplift by segment, model comparison, and the uncertainty behind each number |
| Head of marketing / finance | Incremental return on ad spend vs. the current approach, with honest limitations |

## 3. Intervention, outcomes, population
| Item | Definition in this dataset |
|---|---|
| **Intervention (treatment)** | Being assigned to the group that can be targeted by ads (`treatment = 1`) |
| **Control** | Randomly held out from ad targeting (`treatment = 0`) |
| **Primary modelling outcome** | `visit`: user visits the advertiser site in the test window (4.7% base rate) |
| **Business outcome** | `conversion`: user converts in the test window (0.29% base rate) |
| **Outcome window** | Fixed by Criteo's test; same for both groups |
| **Population** | All 13,979,592 users in the test. No eligibility filter is applied. |
| **Estimand** | Effect of **assignment** (intent to treat). Not the effect of seeing an ad. |

**Why visit is the primary modelling outcome:** conversions are 16x rarer, and the
conversion uplift (about 0.1 points) is too small to rank individuals reliably. We train and
compare models on visit uplift and always report conversion uplift alongside. If conversion
models turn out stable enough (Step 6–7), we will use them for the value calculation.

**Why exposure is not used:** exposure happens after assignment and depends on user activity,
so it is a post-treatment variable. Conditioning on it breaks randomisation (see
`data/README.md`). It is used only to audit the experiment.

## 4. Business objective
Maximise **incremental net value** under a contact budget:

```
net value = value_per_conversion x incremental conversions
          + value_per_visit      x incremental visits
          - cost_per_contact     x users targeted
```
Default scenario values (configurable in `configs/config.yaml`): 50 per conversion, 1 per
visit, 0.05 per targeted user. **These are assumptions, not Criteo figures.** Step 9 runs a
sensitivity analysis over them. Budgets considered: targeting 10%, 20% or 30% of users.

## 5. The four customer types (model-based, never observed)
| Segment | Behaviour if targeted / not targeted | Action |
|---|---|---|
| Persuadables | respond only if targeted | **Target** |
| Sure things | respond either way | Don't pay for them |
| Lost causes | never respond | Don't pay for them |
| Sleeping dogs | respond *less* if targeted | **Avoid** |

Each user is only ever observed in one group, so these labels are estimates from a model,
not facts about individuals.

## 6. Cost of errors
- Targeting a sure thing or lost cause: wastes the contact cost.
- Targeting a sleeping dog: wastes the cost **and** loses a response.
- Missing a persuadable: loses the incremental value.

## 7. Success criteria
We set numeric targets only after the experimental estimates (Step 4) and baselines (Step 5)
exist. Success means:
1. The uplift model beats a **response-only targeting baseline** at the same budget, on
   Qini / AUUC and policy value, on a held-out randomised test split, with uncertainty.
2. The result is expressed as **incremental value under a defined budget**, not raw
   conversion rate.
3. If the data cannot support a reliable conclusion (e.g. for conversions), we say so.

## 8. Causal safeguards
- Assignment is randomised (85/15) and audited: sample-ratio check, covariate balance,
  exposure only in treatment (`src/validation.py`). A small residual imbalance from pooling
  several tests is corrected with doubly robust (AIPW) estimates (Step 4).
- Only the 12 pre-treatment features are model inputs; post-treatment columns
  (`exposure`, `visit`, `conversion`) are listed in the config and excluded.
- Splits are stratified by treatment and outcome so the test split remains a valid
  randomised experiment.
- Customer-level uplift is always described as an estimate.

## 9. Roadmap
See the project README for the 10-step plan.
