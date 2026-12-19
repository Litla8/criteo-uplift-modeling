import numpy as np
import pandas as pd

from src.monitoring import build_reference, drift_report, log_event, psi, validate_input

FEATS = [f"f{i}" for i in range(12)]


def ref_and_frame(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 12)), columns=FEATS)
    return build_reference(X), X


def test_validate_ok_and_errors():
    ref, X = ref_and_frame()
    assert validate_input(X.head(100), ref)["ok"]
    r = validate_input(X.drop(columns=["f3"]), ref)
    assert not r["ok"] and "f3" in r["errors"][0]
    bad = X.head(10).copy()
    bad.loc[0, "f5"] = np.nan
    assert not validate_input(bad, ref)["ok"]
    assert not validate_input(X.head(0), ref)["ok"]


def test_validate_warnings():
    ref, X = ref_and_frame()
    shifted = X.head(200).assign(f1=X["f1"].head(200) + 100, treatment=1)
    r = validate_input(shifted, ref)
    assert r["ok"]
    assert any("f1" in w for w in r["warnings"]) and any("treatment" in w for w in r["warnings"])


def test_psi_and_drift():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    ref, X = ref_and_frame()
    same = drift_report(ref_and_frame(seed=1)[1], ref)
    assert (same["status"] == "ok").all()
    moved = drift_report(X.assign(f2=X["f2"] + 1.5), ref)
    assert moved.iloc[0]["feature"] == "f2" and moved.iloc[0]["status"] == "alert"


def test_log_event(tmp_path):
    p = tmp_path / "log" / "x.jsonl"
    log_event(p, {"event": "a"})
    log_event(p, {"event": "b"})
    assert len(p.read_text().splitlines()) == 2
