# Data: Criteo Uplift Prediction Dataset (v2.1)

## Source and terms
- **Publisher:** Criteo AI Lab. Dataset page: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- **Paper:** Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling*,
  AdKDD 2018 (v2.1 re-release described in arXiv:2111.10106).
- **License:** CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution). Fine for a
  portfolio project; do **not** redistribute the raw file in this repo.
- **Version:** v2.1. Earlier versions had a leakage issue that v2.1 fixed; always use v2.1.

## Where the file goes
```
data/raw/criteo-uplift-v2.1.csv      3.2 GB, 13,979,592 rows, 16 columns (git-ignored)
```
`python -m src.ingestion` converts it once to `data/interim/criteo.parquet` (full) and
`data/interim/criteo_sample.parquet` (10% stratified sample). Both are git-ignored and can be
regenerated at any time.

## How the data was generated
Criteo combined **several advertisers' incrementality tests**. In each test a random share of
users was held out and prevented from being targeted by advertising (control); the rest could be
targeted (treatment). The tests had different treatment ratios, so Criteo sub-sampled each one to
the same global 85% ratio (otherwise the unreleased test id would confound treatment). Outcomes
were recorded over a **2-week** window. Assignment is **randomised**, which is what makes causal
(uplift) estimates possible. Source: Diemert et al., arXiv:2111.10106.

**The raw CSV is not shuffled.** It comes in long blocks of only-treated and only-control rows
(the first 1M rows are 100% treated). Never use `nrows=` or row position to sample or split.

## Data dictionary
| Column | Type | Role | Description |
|---|---|---|---|
| `f0` … `f11` | float32 | **Pre-treatment features** (model inputs) | 12 user features, anonymised and randomly projected by Criteo. Not interpretable by name. Many are coarse (few distinct values). |
| `treatment` | int8 (0/1) | **Treatment assignment** | 1 = user in the group that could be targeted by ads; 0 = held-out control. Randomised, 85% / 15% by design. |
| `exposure` | int8 (0/1) | Post-treatment, **audit only** | 1 = user was actually shown an ad. Only possible in treatment. Depends on ad auctions and user activity after assignment, so it is **never** a feature and we never condition on it. |
| `visit` | int8 (0/1) | **Outcome** (primary for modelling) | User visited the advertiser's website during the test window. |
| `conversion` | int8 (0/1) | **Outcome** (business) | User converted (e.g. purchased) during the test window. Only happens after a visit. |
| `row_id` | int64 | Key (added by us) | Row position in the raw CSV, added at ingestion for traceability. Not a feature. |

There is no user id and no timestamp. The test window is fixed by Criteo and not given.

## Full-data facts (counted on the full CSV, 2026-12-19)
| | Control | Treatment | Total |
|---|---|---|---|
| Users | 2,096,937 | 11,882,655 | 13,979,592 |
| Share | 15.0% | 85.0% | |
| Exposure rate | 0% | 3.60% | 3.06% |
| Visit rate | 3.820% | 4.854% | 4.70% |
| Conversion rate | 0.194% | 0.309% | 0.29% |

- Naive (ITT) visit lift: **+1.03 points (+27%)**. Conversion lift: **+0.115 points (+59%)**.
  Confidence intervals come in Step 4.
- Treated share is 0.8500001, so there is no sample-ratio mismatch (chi-square p = 0.999).
- No control user has `exposure = 1`; no row has `conversion = 1` without `visit = 1`.
- **Why exposure is off-limits:** treated users who were exposed visit at 41.5%, treated users
  who were not exposed visit at 3.49%, which is *below* the control rate (3.82%). Exposure is
  strongly selected (active users see more ads), so comparing exposed vs. unexposed users
  would wildly overstate the ad effect. We estimate the effect of **assignment** (intent to
  treat), which randomisation protects.

## Known quirks
- Features are anonymised: we can rank and segment users but cannot explain segments in
  business terms ("f6 is low" has no plain-language meaning).
- Duplicate rows are common on the full data: 1,655,747 exact duplicate rows (11.8%) and
  2,120,151 duplicate feature vectors (15.2%), versus about 0.2% in a 1% sample. The share grows
  with sample size because the anonymised features are coarse (several have under 100 distinct
  values), so many different users share every value. There is no user id to tell real
  duplicates from look-alike users, so duplicates are reported, not removed. Features are
  stored as float32, which can merge a few values that differ only beyond 7 digits.
- Outcomes are rare (visit 4.7%, conversion 0.29%) and the uplift itself is small (about one
  point), so individual-level uplift estimates will be noisy. This is the central modelling
  challenge.
