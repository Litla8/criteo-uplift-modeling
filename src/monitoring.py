"""Input validation, feature drift (PSI) and JSON-lines logging for the scoring service.

The reference profile (per-feature min/max and decile edges) is computed on the training split by
`python -m src.export_artifacts` and saved to models/reference.json.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PSI_WARN, PSI_ALERT = 0.10, 0.25


def build_reference(X: pd.DataFrame, n_bins: int = 10) -> dict:
    feats = {}
    for c in X.columns:
        x = X[c].to_numpy(np.float64)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        feats[c] = {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std()),
                    "edges": edges.tolist(), "shares": (counts / counts.sum()).tolist()}
    return {"features": list(X.columns), "n": int(len(X)), "profile": feats}


def validate_input(df: pd.DataFrame, reference: dict, max_out_of_range: float = 0.01) -> dict:
    """Errors block scoring (missing columns, non-numeric, NaN/inf, empty); warnings don't
    (values outside the training range, unknown extra columns)."""
    errors, warnings = [], []
    feats = reference["features"]
    if len(df) == 0:
        errors.append("no rows")
    missing = [c for c in feats if c not in df.columns]
    if missing:
        errors.append(f"missing feature columns: {missing}")
    leak = [c for c in ("treatment", "exposure", "visit", "conversion") if c in df.columns]
    if leak:
        warnings.append(f"ignored non-feature columns: {leak} (post-treatment columns are never model inputs)")
    for c in [c for c in feats if c in df.columns]:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.isna().any() or not np.isfinite(x.to_numpy(np.float64)).all():
            errors.append(f"{c}: non-numeric, missing or infinite values")
            continue
        p = reference["profile"][c]
        tol = 1e-6 * max(1.0, p["max"] - p["min"])      # float32 / CSV round-trip slack
        share = float(((x < p["min"] - tol) | (x > p["max"] + tol)).mean())
        if share > max_out_of_range:
            warnings.append(f"{c}: {share:.1%} of values outside the training range [{p['min']:.3g}, {p['max']:.3g}]")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(df: pd.DataFrame, reference: dict) -> pd.DataFrame:
    rows = []
    for c in reference["features"]:
        p = reference["profile"][c]
        edges = np.asarray(p["edges"])
        counts = np.bincount(np.searchsorted(edges, df[c].to_numpy(np.float64), side="right"), minlength=len(edges) + 1)
        v = psi(p["shares"], counts / counts.sum())
        rows.append({"feature": c, "psi": v, "reference_mean": p["mean"], "current_mean": float(df[c].mean()),
                     "status": "alert" if v >= PSI_ALERT else "warn" if v >= PSI_WARN else "ok"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def log_event(path: str | Path, event: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}, default=str) + "\n")
