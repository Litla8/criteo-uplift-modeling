import numpy as np
import pandas as pd
import pytest

from src.datasets import LeakageError, check_feature_list, load_split, model_inputs
from src.ingestion import FEATURE_COLS
from src.split import assign_splits, split_report, strata_key
from tests.conftest import make_frame


@pytest.fixture
def big():
    df = make_frame(n=40_000, seed=3)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def test_strata_key_unique_per_combination():
    df = pd.DataFrame({"treatment": [0, 0, 1, 1], "visit": [0, 1, 0, 1], "conversion": [0, 0, 0, 1]})
    assert len(set(strata_key(df))) == 4


def test_shares_exact_and_disjoint(big):
    s = assign_splits(big, 0.3, 0.2, seed=1)
    assert s.isin(["train", "valid", "test"]).all()
    assert (s == "test").mean() == pytest.approx(0.30, abs=0.001)
    assert (s == "valid").mean() == pytest.approx(0.14, abs=0.001)
    assert (s == "train").mean() == pytest.approx(0.56, abs=0.001)


def test_stratification_preserves_mix(big):
    s = assign_splits(big, 0.3, 0.2, seed=1)
    for name in ("train", "valid", "test"):
        part = big[s == name]
        for col in ("treatment", "visit", "conversion"):
            assert part[col].mean() == pytest.approx(big[col].mean(), abs=0.003)


def test_deterministic_and_seed_dependent(big):
    a = assign_splits(big, seed=7)
    assert a.equals(assign_splits(big, seed=7))
    assert not a.equals(assign_splits(big, seed=8))


def test_ignores_row_order(big):
    """Splitting a file sorted by treatment (like the raw CSV) still gives balanced splits."""
    ordered = big.sort_values("treatment", kind="stable").reset_index(drop=True)
    s = assign_splits(ordered, seed=1)
    for name in ("train", "valid", "test"):
        assert ordered.loc[s == name, "treatment"].mean() == pytest.approx(ordered["treatment"].mean(), abs=0.002)


def test_bad_fraction_rejected(big):
    with pytest.raises(ValueError):
        assign_splits(big, test_fraction=1.2)


def test_split_report_passes(big):
    rep = split_report(big, assign_splits(big, seed=1))
    assert rep["checks"]["complete_and_disjoint"] and rep["checks"]["treated_share_matches"]
    assert set(rep["splits"]) == {"train", "valid", "test"}


def test_model_inputs_only_features(big):
    X, t, y = model_inputs(big, "visit")
    assert list(X.columns) == FEATURE_COLS
    assert set(np.unique(t)) <= {0, 1} and len(y) == len(big)


@pytest.mark.parametrize("col", ["exposure", "visit", "conversion", "treatment", "row_id"])
def test_leaky_columns_rejected(col):
    with pytest.raises(LeakageError):
        check_feature_list(FEATURE_COLS + [col])


def test_unknown_outcome_rejected(big):
    with pytest.raises(ValueError):
        model_inputs(big, "exposure")


def test_no_dev_subset_for_test(tmp_path):
    with pytest.raises(ValueError):
        load_split("test", dev=True, processed_dir=tmp_path)


def test_real_splits_if_present():
    from src.config import load_config
    d = load_config()["paths"]["processed_dir"]
    if not (d / "split_assignment.parquet").exists():
        pytest.skip("splits not built yet")
    a = pd.read_parquet(d / "split_assignment.parquet")
    assert a["row_id"].is_unique
    assert (a["split"] == "test").mean() == pytest.approx(0.30, abs=0.001)
    valid = load_split("valid")
    assert set(valid["row_id"]).isdisjoint(set(a.loc[a["split"] == "test", "row_id"]))
