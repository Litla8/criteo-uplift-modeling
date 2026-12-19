"""Load the Criteo Uplift v2.1 data with an explicit schema.

The raw CSV is 3.2 GB (~14M rows). Reading it with pandas every time is slow, so
`python -m src.ingestion` converts it once, chunk by chunk, into:
    data/interim/criteo.parquet         full data, compact dtypes (~0.7 GB in memory)
    data/interim/criteo_sample.parquet  stratified random sample for fast iteration

Usage:
    python -m src.ingestion                 # convert using configs/config.yaml
    from src.ingestion import load_data
    df = load_data(sample=True)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLS = [f"f{i}" for i in range(12)]
TREATMENT_COL = "treatment"
OUTCOME_COLS = ["visit", "conversion"]
EXPOSURE_COL = "exposure"
FLAG_COLS = [TREATMENT_COL, "conversion", "visit", EXPOSURE_COL]
COLUMNS = FEATURE_COLS + FLAG_COLS  # order in the official CSV (16 columns)

# Features are dense anonymised floats; float32 halves memory with no practical loss.
# Flags are 0/1 and fit in int8.
SCHEMA = {**{c: "float32" for c in FEATURE_COLS}, **{c: "int8" for c in FLAG_COLS}}


def _check_header(columns) -> None:
    cols = list(columns)
    if cols != COLUMNS:
        missing = [c for c in COLUMNS if c not in cols]
        extra = [c for c in cols if c not in COLUMNS]
        raise ValueError(
            f"Unexpected CSV header. missing={missing} extra={extra}; "
            f"expected columns in order: {COLUMNS}"
        )


def _coerce(chunk: pd.DataFrame) -> pd.DataFrame:
    """Apply SCHEMA. Flags must be exactly 0/1 with no gaps: a bad flag is a broken
    data contract, so we fail loudly instead of guessing."""
    for c in FLAG_COLS:
        vals = chunk[c]
        bad = vals.isna() | ~vals.isin([0, 1])
        if bad.any():
            raise ValueError(f"Column {c!r} has {int(bad.sum())} values that are not 0/1")
    return chunk.astype(SCHEMA)


def read_criteo_csv(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read the raw CSV (or its first `nrows` rows) into a DataFrame with SCHEMA."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    df = pd.read_csv(path, nrows=nrows, dtype="float64")
    _check_header(df.columns)
    return _coerce(df)


def iter_csv_chunks(path: str | Path, chunksize: int = 1_000_000):
    """Yield schema-checked chunks of the raw CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype="float64"):
        _check_header(chunk.columns)
        yield _coerce(chunk)


def stratified_sample(
    df: pd.DataFrame,
    fraction: float,
    seed: int = 42,
    strata: tuple[str, ...] = (TREATMENT_COL, "visit"),
) -> pd.DataFrame:
    """Random sample that keeps the treatment x outcome mix of the full data."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return df.groupby(list(strata), group_keys=False).sample(frac=fraction, random_state=seed)


def csv_to_parquet(
    csv_path: str | Path,
    out_path: str | Path,
    sample_path: str | Path | None = None,
    sample_fraction: float = 0.1,
    seed: int = 42,
    chunksize: int = 1_000_000,
    verbose: bool = True,
) -> dict:
    """Stream the CSV into one parquet file (and optionally a stratified sample).
    Returns row counts. Memory use stays at about one chunk."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path, t0 = Path(out_path), time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer, samples, n_rows = None, [], 0
    try:
        for i, chunk in enumerate(iter_csv_chunks(csv_path, chunksize)):
            # row_id = position in the raw CSV, so any row can be traced back to the source
            chunk.insert(0, "row_id", np.arange(n_rows, n_rows + len(chunk), dtype="int64"))
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            writer.write_table(table)
            if sample_path is not None:
                samples.append(stratified_sample(chunk, sample_fraction, seed + i))
            n_rows += len(chunk)
            if verbose:
                print(f"  chunk {i + 1}: {n_rows:,} rows ({time.time() - t0:.0f}s)", flush=True)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"{csv_path} contains no data rows")

    result = {"rows": n_rows, "parquet": str(out_path)}
    if sample_path is not None:
        sample = pd.concat(samples, ignore_index=True)
        Path(sample_path).parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(sample_path, index=False)
        result.update(sample_rows=len(sample), sample=str(sample_path))
    return result


def load_data(
    path: str | Path | None = None,
    sample: bool = False,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load the converted parquet (full or sample). Falls back to the raw CSV with a
    warning if the parquet has not been built yet."""
    if path is None:
        from src.config import load_config

        cfg = load_config()
        name = "criteo_sample.parquet" if sample else "criteo.parquet"
        path = cfg["paths"]["interim_dir"] / name
        if not Path(path).exists():
            raw = cfg["paths"]["raw_file"]
            print(f"WARNING: {path} not found; reading raw CSV (run `python -m src.ingestion` first)")
            df = read_criteo_csv(raw)
            return df[columns] if columns else df
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    df = read_criteo_csv(path)
    return df[columns] if columns else df


def main(argv: list[str]) -> int:
    from src.config import load_config

    cfg = load_config()
    raw = cfg["paths"]["raw_file"]
    interim = cfg["paths"]["interim_dir"]
    print(f"Converting {raw} -> {interim}")
    res = csv_to_parquet(
        raw,
        interim / "criteo.parquet",
        sample_path=interim / "criteo_sample.parquet",
        sample_fraction=cfg["sample"]["fraction"],
        seed=cfg["sample"]["random_seed"],
        chunksize=cfg["ingestion"]["chunksize"],
    )
    print(f"Done: {res['rows']:,} rows -> {res['parquet']}")
    print(f"Sample: {res['sample_rows']:,} rows -> {res['sample']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
