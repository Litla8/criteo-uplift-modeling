"""Leakage-safe train / validation / test splits for uplift modelling.

Rules (see docs/03_splits.md):
- Random, stratified by treatment x visit x conversion, so every split is itself a small
  randomised experiment with the same 85/15 ratio and outcome mix.
- Never by row position: the raw file is ordered in blocks (Step 2).
- The split is decided once, on the full data, and saved as row_id -> split. Everything
  downstream (dev subsets, models, evaluation) reads that assignment.
- The test split is touched once, for the final evaluation (Step 7).

Run from the project root:
    python -m src.split
Writes:
    data/processed/split_assignment.parquet       row_id, split
    data/processed/{train,valid,test}.parquet     full rows per split
    data/processed/{train,valid}_dev.parquet      stratified subsets for fast iteration
    reports/split_summary.json                    quality checks per split
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.eda import diff_ci, smd_by_group
from src.ingestion import FEATURE_COLS, TREATMENT_COL, stratified_sample

SPLITS = ("train", "valid", "test")
STRATA = (TREATMENT_COL, "visit", "conversion")


def strata_key(df: pd.DataFrame, strata: tuple[str, ...] = STRATA) -> np.ndarray:
    """One integer per row encoding the combination of binary strata columns."""
    key = np.zeros(len(df), dtype=np.int64)
    for c in strata:
        key = key * 2 + df[c].to_numpy(dtype=np.int64)
    return key


def assign_splits(
    df: pd.DataFrame,
    test_fraction: float = 0.30,
    validation_fraction: float = 0.20,
    seed: int = 42,
    strata: tuple[str, ...] = STRATA,
) -> pd.Series:
    """Return a Series (index aligned with df) of 'train' / 'valid' / 'test'.

    Within each stratum, rows are shuffled and cut at exact proportions, so shares are
    exact to within one row per stratum. `validation_fraction` is the share of the
    non-test rows. Deterministic for a given seed and row order of `df`."""
    if not (0 < test_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("fractions must be in (0, 1)")
    rng = np.random.default_rng(seed)
    key = strata_key(df, strata)
    labels = np.empty(len(df), dtype=object)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_fraction))
        n_valid = int(round((len(idx) - n_test) * validation_fraction))
        labels[idx[:n_test]] = "test"
        labels[idx[n_test:n_test + n_valid]] = "valid"
        labels[idx[n_test + n_valid:]] = "train"
    return pd.Series(labels, index=df.index, name="split")


def split_stats(part: pd.DataFrame) -> dict:
    """Size, treated share, outcome rates and ITT effect with 95% CI for one split."""
    t = part[TREATMENT_COL] == 1
    out = {"rows": int(len(part)), "treated_share": round(float(t.mean()), 6)}
    for y in ("visit", "conversion"):
        d = diff_ci(int(part.loc[t, y].sum()), int(t.sum()), int(part.loc[~t, y].sum()), int((~t).sum()))
        out[y] = {k: round(float(v), 6) for k, v in d.items()}
    smd = smd_by_group(part, t)
    out["max_abs_smd_treat_vs_control"] = round(float(smd.abs().max()), 4)
    return out


def split_report(df: pd.DataFrame, split: pd.Series) -> dict:
    """Quality checks: each split mirrors the full data, splits are disjoint and complete,
    and their feature distributions match each other."""
    rep = {"full": split_stats(df), "splits": {}}
    for s in SPLITS:
        rep["splits"][s] = split_stats(df[split == s])
    rep["shares"] = {s: round(float((split == s).mean()), 6) for s in SPLITS}

    # Feature drift between splits: SMD of each split vs the rest. Random splits => ~0.
    rep["max_abs_smd_split_vs_rest"] = {
        s: round(float(smd_by_group(df, split == s).abs().max()), 5) for s in SPLITS
    }
    # Identical feature vectors in test and train are expected (coarse features); report it.
    h = pd.util.hash_pandas_object(df[FEATURE_COLS], index=False).to_numpy()
    in_train = np.isin(h[(split == "test").to_numpy()], h[(split == "train").to_numpy()])
    rep["test_rows_with_feature_vector_seen_in_train"] = round(float(in_train.mean()), 4)

    full = rep["full"]
    checks = {
        "complete_and_disjoint": bool(split.notna().all() and split.isin(SPLITS).all()),
        "treated_share_matches": all(
            abs(v["treated_share"] - full["treated_share"]) < 0.001 for v in rep["splits"].values()
        ),
        "visit_rate_matches": all(
            abs(v["visit"]["rate_t"] - full["visit"]["rate_t"]) < 0.001
            and abs(v["visit"]["rate_c"] - full["visit"]["rate_c"]) < 0.001
            for v in rep["splits"].values()
        ),
        "no_feature_drift_between_splits": all(v < 0.01 for v in rep["max_abs_smd_split_vs_rest"].values()),
    }
    rep["checks"] = checks
    rep["passed"] = all(checks.values())
    return rep


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.ingestion import load_data

    cfg = load_config()
    sp, out_dir = cfg["split"], cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print(f"loaded {len(df):,} rows")
    split = assign_splits(df, sp["test_fraction"], sp["validation_fraction"], sp["random_seed"])

    pd.DataFrame({"row_id": df["row_id"].to_numpy(), "split": split.to_numpy()}).to_parquet(
        out_dir / "split_assignment.parquet", index=False)
    for s in SPLITS:
        part = df[split == s]
        part.to_parquet(out_dir / f"{s}.parquet", index=False)
        print(f"  {s:<5} {len(part):>10,} rows -> {out_dir / (s + '.parquet')}")
        if s != "test":
            dev = stratified_sample(part, cfg["sample"]["fraction"], cfg["sample"]["random_seed"],
                                    strata=STRATA)
            dev.to_parquet(out_dir / f"{s}_dev.parquet", index=False)
            print(f"  {s}_dev {len(dev):>8,} rows (development subset)")

    rep = split_report(df, split)
    rep["config"] = {**sp, "strata": list(STRATA), "dev_fraction": cfg["sample"]["fraction"]}
    path = cfg["paths"]["reports_dir"] / "split_summary.json"
    path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"\n=== split checks: {'PASS' if rep['passed'] else 'FAIL'} ===")
    for k, v in rep["checks"].items():
        print(f"  {'ok ' if v else 'BAD'} {k}")
    print(f"  {'split':<6}{'rows':>12}{'treated':>9}{'visit uplift (95% CI)':>34}{'max SMD':>9}")
    for s, v in rep["splits"].items():
        u = v["visit"]
        print(f"  {s:<6}{v['rows']:>12,}{v['treated_share']:>9.4f}"
              f"{u['uplift']:>+12.4%} ({u['lo']:+.4%}, {u['hi']:+.4%}){v['max_abs_smd_treat_vs_control']:>9.4f}")
    print(f"  test rows whose feature vector also appears in train: "
          f"{rep['test_rows_with_feature_vector_seen_in_train']:.1%}")
    print(f"  report -> {path}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
