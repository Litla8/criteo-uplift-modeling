"""Score users: features -> baseline visit probability, visit and conversion uplift, value score,
segment and contact decision. Shared by the FastAPI service and the Streamlit app.

    from src.scoring import UpliftScorer
    scorer = UpliftScorer.load()
    scored = scorer.score(users_df, value_per_conversion=50, value_per_visit=1, cost_per_contact=0.05)

Models (from Steps 6-9):
  uplift_s_learner_visit      baseline (no-ads visit probability) + visit uplift -> segment (Step 8)
  uplift_dr_learner_visit     visit uplift          } value score (Step 9):
  uplift_dr_learner_conversion conversion uplift    } v_conv * tau_conv + v_visit * tau_visit
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.monitoring import validate_input
from src.segments import SEG_LABELS, assign_segments, s_learner_arms

MODEL_FILES = {"s_visit": "uplift_s_learner_visit.joblib", "dr_visit": "uplift_dr_learner_visit.joblib",
               "dr_conversion": "uplift_dr_learner_conversion.joblib"}


class InputValidationError(ValueError):
    def __init__(self, report):
        super().__init__("; ".join(report["errors"]))
        self.report = report


@dataclass
class UpliftScorer:
    models: dict
    reference: dict
    segment_cfg: dict
    decision: dict
    model_version: str

    @classmethod
    def load(cls, cfg: dict | None = None, models_dir: str | Path | None = None) -> "UpliftScorer":
        cfg = cfg or load_config()
        m = Path(models_dir or cfg["paths"]["models_dir"])
        paths = {k: m / f for k, f in MODEL_FILES.items()}
        for p in [*paths.values(), m / "reference.json"]:
            if not p.exists():
                raise FileNotFoundError(f"{p} missing. Run the pipeline, then: python -m src.export_artifacts")
        version = f"uplift@{pd.Timestamp(paths['dr_conversion'].stat().st_mtime, unit='s'):%Y-%m-%d}"
        return cls({k: joblib.load(p) for k, p in paths.items()}, json.loads((m / "reference.json").read_text()),
                   cfg["segments"], cfg["decision"], version)

    @property
    def features(self) -> list[str]:
        return self.reference["features"]

    def score(self, df: pd.DataFrame, value_per_conversion: float | None = None, value_per_visit: float | None = None,
              cost_per_contact: float | None = None) -> pd.DataFrame:
        report = validate_input(df, self.reference)
        if not report["ok"]:
            raise InputValidationError(report)
        vc = self.decision["value_per_conversion"] if value_per_conversion is None else value_per_conversion
        vv = self.decision["value_per_visit"] if value_per_visit is None else value_per_visit
        cost = self.decision["cost_per_contact"] if cost_per_contact is None else cost_per_contact
        X = df[self.features].apply(pd.to_numeric).astype(np.float32).reset_index(drop=True)
        mu0, mu1 = s_learner_arms(self.models["s_visit"], X)
        tv = self.models["dr_visit"].predict(X)
        tc = self.models["dr_conversion"].predict(X)
        out = pd.DataFrame({
            "baseline_visit_prob": mu0, "visit_uplift": mu1 - mu0, "visit_uplift_dr": tv, "conversion_uplift": tc})
        out["value_score"] = vc * tc + vv * tv
        out["segment"] = assign_segments(mu0, mu1, self.segment_cfg["uplift_high"], self.segment_cfg["uplift_negative"],
                                         self.segment_cfg["baseline_high"])
        out["segment_label"] = out["segment"].map(SEG_LABELS)
        out["contact"] = out["value_score"] > cost
        out.attrs["warnings"] = report["warnings"]
        out.attrs["prices"] = {"value_per_conversion": vc, "value_per_visit": vv, "cost_per_contact": cost}
        return out

    def info(self) -> dict:
        return {"model_version": self.model_version, "features": self.features,
                "models": {k: type(v).__name__ for k, v in self.models.items()},
                "segment_rules": self.segment_cfg, "default_prices": {k: self.decision[k] for k in
                                                                     ("value_per_conversion", "value_per_visit", "cost_per_contact")},
                "contact_rule": "value_score > cost_per_contact, value_score = v_conv * conversion_uplift + v_visit * visit_uplift_dr"}
