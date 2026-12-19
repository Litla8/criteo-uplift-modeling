"""Data-quality checks and a treatment-assignment audit for the Criteo uplift data.

Run from the project root (after `python -m src.ingestion`):
    python -m src.validation             # full data
    python -m src.validation --sample    # development sample (fast)
Writes reports/data_validation.json (or data_validation_sample.json).

Hard checks (must pass): schema, missing values, 0/1 flags, finite features,
exposure only in treatment, conversion implies visit, sample-ratio mismatch (SRM),
covariate balance. Everything else is reported as information.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from src.ingestion import COLUMNS, EXPOSURE_COL, FEATURE_COLS, FLAG_COLS, OUTCOME_COLS, TREATMENT_COL


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ValidationReport:
    dataset: str
    n_rows: int
    checks: list[CheckResult] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


# ---------------------------------------------------------------- hard checks
def check_schema(df: pd.DataFrame) -> CheckResult:
    cols = [c for c in df.columns if c != "row_id"]
    ok = cols == COLUMNS
    return CheckResult("schema", ok, "16 expected columns in order" if ok else f"got {cols}")


def check_missing(df: pd.DataFrame) -> CheckResult:
    n = int(df[COLUMNS].isna().sum().sum())
    return CheckResult("no_missing_values", n == 0, f"{n} missing cells")


def check_binary_flags(df: pd.DataFrame) -> CheckResult:
    bad = {c: int((~df[c].isin([0, 1])).sum()) for c in FLAG_COLS}
    bad = {c: n for c, n in bad.items() if n}
    return CheckResult("flags_are_binary", not bad, f"non-0/1 counts: {bad}" if bad else "all flags 0/1")


def check_finite(df: pd.DataFrame) -> CheckResult:
    n = sum(int((~np.isfinite(df[c].to_numpy())).sum()) for c in FEATURE_COLS)  # column-wise: low memory
    return CheckResult("features_finite", n == 0, f"{n} non-finite feature values")


def check_exposure_only_in_treatment(df: pd.DataFrame) -> CheckResult:
    """Control users are never shown the ad, so exposure must be 0 for all of them.
    Exposure is a post-treatment variable: it is audited here, never used as a feature."""
    n = int(((df[TREATMENT_COL] == 0) & (df[EXPOSURE_COL] == 1)).sum())
    return CheckResult("exposure_only_in_treatment", n == 0, f"{n} control rows with exposure=1")


def check_conversion_implies_visit(df: pd.DataFrame) -> CheckResult:
    """A conversion is recorded after a visit to the advertiser site."""
    n = int(((df["conversion"] == 1) & (df["visit"] == 0)).sum())
    return CheckResult("conversion_implies_visit", n == 0, f"{n} rows with conversion=1 and visit=0")


def srm_test(n_treated: int, n_total: int, expected_ratio: float) -> tuple[float, float]:
    """Chi-square goodness-of-fit test of the treated share against the design ratio.
    Returns (chi2, p_value). A tiny p-value means the split is not what the design
    promised (sample-ratio mismatch), which would undermine every causal estimate."""
    observed = np.array([n_treated, n_total - n_treated], dtype=float)
    expected = np.array([expected_ratio, 1 - expected_ratio]) * n_total
    chi2, p = stats.chisquare(observed, expected)
    return float(chi2), float(p)


def check_srm(df: pd.DataFrame, expected_ratio: float, alpha: float) -> CheckResult:
    n, nt = len(df), int(df[TREATMENT_COL].sum())
    chi2, p = srm_test(nt, n, expected_ratio)
    return CheckResult(
        "no_sample_ratio_mismatch",
        p >= alpha,
        f"treated share {nt / n:.5f} vs design {expected_ratio}; chi2={chi2:.2f}, p={p:.3g}",
    )


def standardized_mean_differences(df: pd.DataFrame) -> pd.Series:
    """SMD per feature: (mean_T - mean_C) / sqrt((var_T + var_C) / 2).
    Under randomisation every |SMD| should be close to 0."""
    t = (df[TREATMENT_COL] == 1).to_numpy()
    out = {}
    for c in FEATURE_COLS:  # one column at a time keeps memory low on the full 14M rows
        x = df[c].to_numpy(dtype="float64")
        xt, xc = x[t], x[~t]
        pooled = np.sqrt((xt.var(ddof=1) + xc.var(ddof=1)) / 2)
        out[c] = float((xt.mean() - xc.mean()) / pooled) if pooled > 0 else 0.0
    return pd.Series(out)


def check_balance(df: pd.DataFrame, threshold: float) -> tuple[CheckResult, dict]:
    smd = standardized_mean_differences(df)
    worst = smd.abs().idxmax()
    bad = smd[smd.abs() > threshold].round(4).to_dict()
    res = CheckResult(
        "covariates_balanced",
        not bad,
        f"max |SMD| {abs(smd[worst]):.4f} ({worst}); threshold {threshold}"
        + (f"; imbalanced: {bad}" if bad else ""),
    )
    return res, smd.round(5).to_dict()


# ---------------------------------------------------------------- information
def outcome_rates(df: pd.DataFrame) -> dict:
    """Per-arm outcome rates and the naive difference (formal CIs come in Step 4)."""
    out = {}
    g = df.groupby(TREATMENT_COL)
    for y in OUTCOME_COLS:
        r = g[y].mean()
        rc, rt = float(r.get(0, np.nan)), float(r.get(1, np.nan))
        out[y] = {
            "rate_control": round(rc, 6),
            "rate_treatment": round(rt, 6),
            "absolute_lift": round(rt - rc, 6),
            "relative_lift": round((rt - rc) / rc, 4) if rc > 0 else None,
            "positives": int(df[y].sum()),
        }
    return out


def duplicate_summary(df: pd.DataFrame) -> dict:
    """Users are anonymised; identical feature vectors are expected (coarse features),
    so duplicates are reported, not removed. Rows identical on features but with a
    different treatment are what matter for overlap, and are counted separately."""
    # Hash each row to one uint64 first: far less memory than DataFrame.duplicated on 14M rows.
    def n_dup(cols):
        return int(pd.util.hash_pandas_object(df[cols], index=False).duplicated().sum())

    feat_dup = n_dup(FEATURE_COLS)
    return {
        "exact_duplicate_rows": n_dup(COLUMNS),
        "duplicate_feature_vectors": feat_dup,
        "duplicate_feature_vector_share": round(feat_dup / len(df), 5),
    }


def feature_profile(df: pd.DataFrame) -> dict:
    x = df[FEATURE_COLS]
    mode_share = {c: round(float(x[c].value_counts(normalize=True).iloc[0]), 4) for c in FEATURE_COLS}
    return {
        "n_unique": x.nunique().to_dict(),
        "mode_share": mode_share,  # share of rows sitting on the most common value
        "min": x.min().round(4).astype(float).to_dict(),
        "max": x.max().round(4).astype(float).to_dict(),
    }


def validate_frame(
    df: pd.DataFrame,
    dataset: str = "criteo-uplift-v2.1",
    expected_ratio: float = 0.85,
    srm_alpha: float = 0.001,
    smd_threshold: float = 0.1,
) -> ValidationReport:
    rep = ValidationReport(dataset, len(df))
    schema = check_schema(df)
    rep.checks.append(schema)
    if not schema.passed:  # nothing else is meaningful
        return rep
    rep.checks += [
        check_missing(df),
        check_binary_flags(df),
        check_finite(df),
        check_exposure_only_in_treatment(df),
        check_conversion_implies_visit(df),
        check_srm(df, expected_ratio, srm_alpha),
    ]
    balance, smd = check_balance(df, smd_threshold)
    rep.checks.append(balance)

    t = df[TREATMENT_COL] == 1
    rep.info = {
        "n_treatment": int(t.sum()),
        "n_control": int((~t).sum()),
        "treated_share": round(float(t.mean()), 6),
        "exposure_rate_in_treatment": round(float(df.loc[t, EXPOSURE_COL].mean()), 6),
        "outcomes": outcome_rates(df),
        "visit_rate_by_exposure_in_treatment": {
            str(k): round(float(v), 6) for k, v in df[t].groupby(EXPOSURE_COL)["visit"].mean().items()
        },
        "smd": smd,
        "duplicates": duplicate_summary(df),
        "features": feature_profile(df),
    }
    return rep


def print_report(rep: ValidationReport) -> None:
    print(f"\n=== {rep.dataset}: {'PASS' if rep.passed else 'FAIL'}  ({rep.n_rows:,} rows) ===")
    for c in rep.checks:
        print(f"  {'ok ' if c.passed else 'BAD'} {c.name}: {c.detail}")
    if rep.info:
        i = rep.info
        print(f"  treatment={i['n_treatment']:,}  control={i['n_control']:,}  "
              f"exposure rate (treated)={i['exposure_rate_in_treatment']:.4f}")
        for y, r in i["outcomes"].items():
            rel = "n/a" if r["relative_lift"] is None else f"{r['relative_lift']:+.1%}"
            print(f"  {y:<10} control={r['rate_control']:.5f}  treatment={r['rate_treatment']:.5f}  "
                  f"lift={r['absolute_lift']:+.5f} ({rel})")
        d = i["duplicates"]
        print(f"  duplicate rows={d['exact_duplicate_rows']:,}  "
              f"duplicate feature vectors={d['duplicate_feature_vectors']:,}")


def main(argv: list[str]) -> int:
    from src.config import load_config
    from src.ingestion import load_data

    cfg = load_config()
    use_sample = "--sample" in argv
    df = load_data(sample=use_sample)
    exp = cfg["experiment"]
    name = "criteo-uplift-v2.1" + (" (sample)" if use_sample else "")
    rep = validate_frame(df, name, exp["expected_treatment_ratio"], exp["srm_alpha"], exp["balance_smd_threshold"])
    print_report(rep)
    out_dir = cfg["paths"]["reports_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("data_validation_sample.json" if use_sample else "data_validation.json")
    out.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    print(f"  report -> {out}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
