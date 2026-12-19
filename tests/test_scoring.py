import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.monitoring import build_reference
from src.scoring import MODEL_FILES, InputValidationError, UpliftScorer
from src.uplift_models import DRLearner, SLearner

ROOT = Path(__file__).resolve().parents[1]
FEATS = [f"f{i}" for i in range(12)]
CFG = {"segments": {"uplift_high": 0.01, "uplift_negative": -0.002, "baseline_high": 0.10},
       "decision": {"value_per_conversion": 50, "value_per_visit": 1, "cost_per_contact": 0.05},
       "paths": {}}


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame(rng.normal(size=(n, 12)).astype(np.float32), columns=FEATS)
    t = (rng.random(n) < 0.85).astype(np.int8)
    v = (rng.random(n) < 0.05 + 0.05 * t * (X["f0"] > 0)).astype(int)
    c = v * (rng.random(n) < 0.2)
    d = tmp_path_factory.mktemp("models")
    joblib.dump(SLearner().fit(X, t, v), d / MODEL_FILES["s_visit"])
    joblib.dump(DRLearner().fit(X, t, v), d / MODEL_FILES["dr_visit"])
    joblib.dump(DRLearner().fit(X, t, c), d / MODEL_FILES["dr_conversion"])
    (d / "reference.json").write_text(json.dumps(build_reference(X)))
    return d, X


def test_score_columns_and_rule(models_dir):
    d, X = models_dir
    s = UpliftScorer.load(CFG, d)
    out = s.score(X.head(500), cost_per_contact=0.02)
    assert {"baseline_visit_prob", "visit_uplift", "conversion_uplift", "value_score", "segment", "contact"} <= set(out.columns)
    assert (out["contact"] == (out["value_score"] > 0.02)).all()
    assert np.allclose(out["value_score"], 50 * out["conversion_uplift"] + out["visit_uplift_dr"])
    assert set(out["segment"]) <= {"persuadable", "sure_thing", "lost_cause", "sleeping_dog"}
    assert out.attrs["prices"]["cost_per_contact"] == 0.02


def test_score_rejects_missing_feature(models_dir):
    d, X = models_dir
    with pytest.raises(InputValidationError):
        UpliftScorer.load(CFG, d).score(X.drop(columns=["f7"]).head(10))


def test_load_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        UpliftScorer.load(CFG, tmp_path)


def demo_present():
    return (ROOT / "demo" / "models" / "policy_aggregates.parquet").exists()


@pytest.mark.skipif(not demo_present(), reason="demo bundle not built")
def test_api_endpoints():
    from fastapi.testclient import TestClient
    from app.api import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    users = pd.read_csv(ROOT / "demo" / "data" / "sample_users.csv").head(20).to_dict(orient="records")
    r = c.post("/score", json={"users": users})
    assert r.status_code == 200 and len(r.json()["scores"]) == 20
    assert c.post("/score", json={"users": [{"f0": 1.0}]}).status_code == 422
    p = c.post("/policy", json={"value_per_conversion": 50, "value_per_visit": 1, "cost_per_contact": 0.05}).json()
    assert 0 < p["recommended_share"] <= 0.2
    assert c.post("/policy", json={"value_per_conversion": 33}).status_code == 422


@pytest.mark.skipif(not demo_present(), reason="demo bundle not built")
def test_dashboard_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180).run()
    assert not at.exception
    assert any(m.label == "Recommended share to contact" for m in at.metric)
