import pandas as pd
import pytest

from src.ingestion import (COLUMNS, FEATURE_COLS, FLAG_COLS, csv_to_parquet, load_data,
                           read_criteo_csv, stratified_sample)


def test_read_csv_schema_and_dtypes(tiny_csv):
    df = read_criteo_csv(tiny_csv)
    assert list(df.columns) == COLUMNS
    assert len(df) == 2500
    assert all(df[c].dtype == "float32" for c in FEATURE_COLS)
    assert all(df[c].dtype == "int8" for c in FLAG_COLS)


def test_read_csv_nrows(tiny_csv):
    assert len(read_criteo_csv(tiny_csv, nrows=10)) == 10


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_criteo_csv(tmp_path / "nope.csv")


def test_wrong_header_rejected(tmp_path, frame):
    p = tmp_path / "bad.csv"
    frame.rename(columns={"visit": "visits"}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="header"):
        read_criteo_csv(p)


def test_non_binary_flag_rejected(tmp_path, frame):
    frame.loc[0, "treatment"] = 2
    p = tmp_path / "bad.csv"
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match="treatment"):
        read_criteo_csv(p)


def test_parquet_roundtrip_matches_csv(tiny_csv, tmp_path):
    res = csv_to_parquet(tiny_csv, tmp_path / "full.parquet", tmp_path / "sample.parquet",
                         sample_fraction=0.2, chunksize=700, verbose=False)
    assert res["rows"] == 2500
    full = load_data(tmp_path / "full.parquet")
    assert full["row_id"].tolist() == list(range(2500))  # traceable back to CSV order
    csv = read_criteo_csv(tiny_csv)
    pd.testing.assert_frame_equal(full.drop(columns="row_id"), csv)
    sample = load_data(tmp_path / "sample.parquet")
    assert 0.15 < len(sample) / 2500 < 0.25
    assert sample["row_id"].is_unique


def test_stratified_sample_keeps_mix(frame):
    s = stratified_sample(frame, 0.25, seed=3)
    for col in ("treatment", "visit"):
        assert abs(s[col].mean() - frame[col].mean()) < 0.01


def test_stratified_sample_bad_fraction(frame):
    with pytest.raises(ValueError):
        stratified_sample(frame, 0)
