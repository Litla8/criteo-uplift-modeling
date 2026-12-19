"""Load the saved splits and turn them into model inputs.

This is the single place where model inputs are built, so the leakage rule lives here:
only the 12 pre-treatment features may enter a model. Post-treatment columns
(exposure, visit, conversion) and bookkeeping columns (row_id) are rejected.

    from src.datasets import load_split, model_inputs
    train = load_split("train", dev=True)
    X, t, y = model_inputs(train, outcome="visit")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import FEATURE_COLS, OUTCOME_COLS, TREATMENT_COL

POST_TREATMENT = ("exposure", "visit", "conversion")
FORBIDDEN_INPUTS = set(POST_TREATMENT) | {TREATMENT_COL, "row_id"}


class LeakageError(ValueError):
    """Raised when a post-treatment or bookkeeping column is requested as a model input."""


def check_feature_list(features: list[str]) -> list[str]:
    bad = sorted(set(features) & FORBIDDEN_INPUTS)
    if bad:
        raise LeakageError(f"Not allowed as model inputs: {bad}. Only pre-treatment features are.")
    unknown = sorted(set(features) - set(FEATURE_COLS))
    if unknown:
        raise LeakageError(f"Unknown feature columns: {unknown}")
    return list(features)


def load_split(name: str, dev: bool = False, processed_dir: str | Path | None = None) -> pd.DataFrame:
    """Load train / valid / test (or the train/valid dev subset)."""
    if name not in ("train", "valid", "test"):
        raise ValueError(f"unknown split {name!r}")
    if dev and name == "test":
        raise ValueError("there is no dev subset of test: test is used once, in full")
    if processed_dir is None:
        from src.config import load_config
        processed_dir = load_config()["paths"]["processed_dir"]
    path = Path(processed_dir) / (f"{name}_dev.parquet" if dev else f"{name}.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m src.split` first")
    return pd.read_parquet(path)


def model_inputs(
    df: pd.DataFrame,
    outcome: str = "visit",
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (X, treatment, outcome). X holds only allowed pre-treatment features."""
    if outcome not in OUTCOME_COLS:
        raise ValueError(f"outcome must be one of {OUTCOME_COLS}")
    feats = check_feature_list(features or FEATURE_COLS)
    X = df[feats].copy()
    return X, df[TREATMENT_COL].to_numpy(dtype=np.int8), df[outcome].to_numpy(dtype=np.int8)
