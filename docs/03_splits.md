# 03 · Leakage-Safe Splits

Code: `src/split.py` (assignment + quality report), `src/datasets.py` (loading + model-input
contract). Report: `reports/split_summary.json`.

## Design
| Split | Share | Rows | Used for |
|---|---|---|---|
| train | 56% | 7,828,571 | fitting models |
| valid | 14% | 1,957,143 | tuning, model selection, early stopping, choosing the policy threshold |
| test | 30% | 4,193,878 | **once**, final uplift evaluation and policy value (Step 7, 9) |
| train_dev / valid_dev | 10% of train / valid | 782,858 / 195,716 | fast iteration |

- **Random and stratified by treatment × visit × conversion.** Every split is a small randomised
  experiment with the same 85/15 ratio and the same outcome rates per arm. That is why the visit
  uplift is +1.034 pts in all three splits: equal by construction, which removes split-to-split
  noise from model comparisons.
- **Not by row position.** The raw file is ordered in blocks (Step 2); `tests/test_split.py`
  checks that a file sorted by treatment still splits evenly.
- **Decided once on the full data** and saved as `row_id → split`. Dev subsets are drawn from
  inside train / valid, so no test row can leak into development.
- **Why a large test split (30%)?** Uplift is a difference of two rates inside a segment, measured
  mostly on the small control arm. In the top 10% of the test split there are about 63k control
  users, giving a standard error of roughly 0.09 pts on that segment's uplift (95% CI ± 0.17 pts).
  A 10% test split would make that CI about 1.7× wider.

## Leakage contract
`src/datasets.model_inputs()` is the only way later steps build model inputs. It returns the
12 features, treatment and one outcome, and raises `LeakageError` if `exposure`, `visit`,
`conversion`, `treatment` or `row_id` is requested as a feature.

## Results (full data)
| Check | Result |
|---|---|
| Splits complete and disjoint | ✅ |
| Treated share | 0.8500 in every split |
| Visit uplift (95% CI) | train +1.034 (0.996–1.073), valid +1.034 (0.958–1.111), test +1.034 (0.982–1.087) |
| Feature drift between splits (max SMD vs rest) | < 0.01 ✅ |
| Treatment-vs-control max SMD inside each split | 0.047–0.051 (same small residual imbalance as the full data) |
| Test rows whose feature vector also appears in train | 17.7% (different users with identical coarse features, not leakage) |

Runtime about 40 s, peak memory about 3 GB.
