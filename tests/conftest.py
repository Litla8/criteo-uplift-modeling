import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion import COLUMNS, FEATURE_COLS  # noqa: E402


def make_frame(n=4000, treated_share=0.85, seed=0):
    """Synthetic data with the Criteo layout and a real treatment effect on visits."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    t = (rng.random(n) < treated_share).astype(int)
    exposure = t * (rng.random(n) < 0.3)
    visit = (rng.random(n) < 0.04 + 0.02 * t + 0.05 * exposure).astype(int)
    conversion = visit * (rng.random(n) < 0.1)
    df["treatment"], df["conversion"], df["visit"], df["exposure"] = t, conversion, visit, exposure
    return df[COLUMNS]


@pytest.fixture
def frame():
    return make_frame()


@pytest.fixture
def tiny_csv(tmp_path):
    df = make_frame(n=2500, seed=1)
    path = tmp_path / "criteo-uplift-v2.1.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def real_sample():
    """Real data checks run only where `python -m src.ingestion` has been run."""
    p = ROOT / "data" / "interim" / "criteo_sample.parquet"
    if not p.exists():
        pytest.skip("converted Criteo sample not present")
    return pd.read_parquet(p)
