"""Export what the app and API need, after the pipeline has run (Steps 3-9):

  models/reference.json           feature profile of the training split (input validation + drift)
  models/policy_aggregates.parquet test users binned by each ranking (campaign simulator, src/simulator.py)
  models/ab_reference.json        per-user outcome spread used by the A/B sample-size calculator

    python -m src.export_artifacts      # ~2 min
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import load_config
from src.datasets import load_split
from src.monitoring import build_reference
from src.simulator import build_aggregates


def ab_reference(test: pd.DataFrame, decision: dict) -> dict:
    """Spread of v_conv * conversion + v_visit * visit per user, by experimental arm."""
    out = {}
    for name, m in {"treated": test["treatment"] == 1, "control": test["treatment"] == 0}.items():
        y = decision["value_per_conversion"] * test.loc[m, "conversion"] + decision["value_per_visit"] * test.loc[m, "visit"]
        out[name] = {"n": int(m.sum()), "mean": float(y.mean()), "sd": float(y.std()),
                     "visit_rate": float(test.loc[m, "visit"].mean()), "conversion_rate": float(test.loc[m, "conversion"].mean())}
    out["prices"] = {k: decision[k] for k in ("value_per_conversion", "value_per_visit", "cost_per_contact")}
    return out


def main():
    cfg = load_config()
    m, p = cfg["paths"]["models_dir"], cfg["paths"]["processed_dir"]
    feats = cfg["columns"]["features"]
    train = load_split("train", dev=True)
    ref = build_reference(train[feats])
    ref["source"] = "train_dev split (10% of train)"
    (m / "reference.json").write_text(json.dumps(ref, indent=1))

    test = load_split("test")[["row_id", *feats, "treatment", "visit", "conversion"]]
    scores = pd.read_parquet(p / "test_scores.parquet")
    dr = pd.read_parquet(p / "test_dr.parquet", columns=["row_id", "psi_visit", "psi_conversion"])
    df = test[["row_id"]].merge(scores, on="row_id").merge(dr, on="row_id")
    if len(df) != len(test):
        raise SystemExit("test_scores / test_dr do not cover the test split: re-run evaluate_uplift and nuisance")
    agg = build_aggregates(df, df)
    agg.to_parquet(m / "policy_aggregates.parquet", index=False)
    (m / "ab_reference.json").write_text(json.dumps(ab_reference(test, cfg["decision"]), indent=1))
    print(f"reference.json ({len(feats)} features), policy_aggregates.parquet ({agg['ranking'].nunique()} rankings x "
          f"{agg['bin'].nunique()} bins, {len(df):,} test users), ab_reference.json")


if __name__ == "__main__":
    main()
