"""FastAPI scoring service for campaign targeting.

Run (from the project root):
    uvicorn app.api:app --reload --port 8000
Docs: http://localhost:8000/docs

Endpoints
  GET  /health       liveness + models loaded
  GET  /model-info   model versions, features, segment rules, default prices
  POST /score        users' features -> baseline, visit / conversion uplift, value score, segment, contact yes/no
  POST /policy       prices -> recommended share to contact and expected net value (from the test-set simulator)

Falls back to the committed demo/ bundle when models/ has not been built.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config
from src.monitoring import log_event
from src.scoring import InputValidationError, UpliftScorer
from src import simulator

CFG = load_config()
DEMO = ROOT / "demo" / "models"
MODELS_DIR = CFG["paths"]["models_dir"] if (CFG["paths"]["models_dir"] / "reference.json").exists() else DEMO
LOG_PATH = ROOT / "reports" / "monitoring" / "api_log.jsonl"
FEATURES = CFG["columns"]["features"]

app = FastAPI(title="Campaign targeting (uplift) API", version="1.0.0",
              description="Scores users for ad targeting: how much more likely they are to visit / convert because of "
                          "the ad (uplift), their value score in money, segment, and whether contacting them pays.")
_state: dict = {}


def scorer() -> UpliftScorer:
    if "scorer" not in _state:
        _state["scorer"] = UpliftScorer.load(CFG, MODELS_DIR)
    return _state["scorer"]


def aggregates() -> pd.DataFrame:
    if "agg" not in _state:
        _state["agg"] = pd.read_parquet(MODELS_DIR / "policy_aggregates.parquet")
    return _state["agg"]


class User(BaseModel):
    user_id: Optional[str] = None
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float


class Prices(BaseModel):
    value_per_conversion: float = Field(CFG["decision"]["value_per_conversion"], gt=0)
    value_per_visit: float = Field(CFG["decision"]["value_per_visit"], ge=0)
    cost_per_contact: float = Field(CFG["decision"]["cost_per_contact"], gt=0)


class ScoreRequest(BaseModel):
    users: List[User] = Field(..., min_length=1, max_length=100_000)
    prices: Prices = Prices()


class UserScore(BaseModel):
    user_id: Optional[str]
    baseline_visit_prob: float
    visit_uplift: float = Field(..., description="S-learner visit uplift (drives the segment)")
    visit_uplift_dr: float = Field(..., description="DR-learner visit uplift (used in the value score)")
    conversion_uplift: float = Field(..., description="DR-learner conversion uplift (used in the value score)")
    value_score: float
    segment: str
    contact: bool


class ScoreResponse(BaseModel):
    model_version: str
    prices: Prices
    contact_share: float
    scores: List[UserScore]
    warnings: List[str] = []


class PolicyRequest(Prices):
    max_share: float = Field(0.20, gt=0, le=1, description="cap on the share of users contacted")


@app.get("/health")
def health():
    try:
        return {"status": "ok", "model_version": scorer().model_version, "artifacts": str(MODELS_DIR.relative_to(ROOT))}
    except Exception as e:  # model files missing
        raise HTTPException(503, f"model not available: {e}")


@app.get("/model-info")
def model_info():
    return scorer().info()


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    df = pd.DataFrame([u.model_dump() for u in req.users])
    s = scorer()
    p = req.prices
    try:
        out = s.score(df, p.value_per_conversion, p.value_per_visit, p.cost_per_contact)
    except InputValidationError as e:
        log_event(LOG_PATH, {"event": "rejected", "errors": e.report["errors"], "n_users": len(df)})
        raise HTTPException(422, {"errors": e.report["errors"], "warnings": e.report["warnings"]})
    scores = [UserScore(user_id=uid, baseline_visit_prob=round(float(r.baseline_visit_prob), 6),
                        visit_uplift=round(float(r.visit_uplift), 6),
                        visit_uplift_dr=round(float(r.visit_uplift_dr), 6), conversion_uplift=round(float(r.conversion_uplift), 6),
                        value_score=round(float(r.value_score), 5), segment=r.segment, contact=bool(r.contact))
              for uid, r in zip(df["user_id"], out.itertuples())]
    log_event(LOG_PATH, {"event": "score", "model_version": s.model_version, "n_users": len(df),
                         "contact_share": float(out["contact"].mean()), "segments": out["segment"].value_counts().to_dict(),
                         "prices": p.model_dump(), "warnings": out.attrs["warnings"]})
    return ScoreResponse(model_version=s.model_version, prices=p, contact_share=float(out["contact"].mean()),
                         scores=scores, warnings=out.attrs["warnings"])


@app.post("/policy")
def policy(req: PolicyRequest):
    """Recommended campaign size for these prices, with expected value per 1M users (test set,
    doubly robust). Prices must be on the simulator grid for the value ranking."""
    if simulator.ratio_key(req.value_per_conversion, req.value_per_visit) not in set(aggregates()["ranking"]):
        raise HTTPException(422, {"error": "value_per_conversion / value_per_visit ratio is not on the simulator grid",
                                  "value_per_conversion_grid": simulator.VALUE_PER_CONVERSION_GRID,
                                  "value_per_visit_grid": simulator.VALUE_PER_VISIT_GRID})
    rec = simulator.recommend(aggregates(), req.value_per_conversion, req.value_per_visit, req.cost_per_contact, req.max_share)
    log_event(LOG_PATH, {"event": "policy", "request": req.model_dump(), "recommended_share": rec["recommended_share"]})
    return {"per_users": 1_000_000, "basis": "test split, 4.19M users, doubly robust estimates", **rec}
