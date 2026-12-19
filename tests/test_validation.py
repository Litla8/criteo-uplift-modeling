import pytest

from src.validation import (check_balance, check_conversion_implies_visit, check_exposure_only_in_treatment,
                            check_missing, check_srm, srm_test, standardized_mean_differences, validate_frame)


def test_clean_synthetic_data_passes(frame):
    rep = validate_frame(frame)
    assert rep.passed, rep.to_dict()["checks"]
    assert rep.info["outcomes"]["visit"]["absolute_lift"] > 0


def test_schema_failure_stops_early(frame):
    rep = validate_frame(frame.drop(columns="f3"))
    assert not rep.passed and len(rep.checks) == 1


def test_missing_detected(frame):
    frame["f0"] = frame["f0"].astype("float64")
    frame.loc[5, "f0"] = float("nan")
    assert not check_missing(frame).passed


def test_control_exposure_detected(frame):
    i = frame.index[frame.treatment == 0][0]
    frame.loc[i, "exposure"] = 1
    assert not check_exposure_only_in_treatment(frame).passed


def test_conversion_without_visit_detected(frame):
    i = frame.index[frame.visit == 0][0]
    frame.loc[i, "conversion"] = 1
    assert not check_conversion_implies_visit(frame).passed


def test_srm_detects_wrong_ratio(frame):
    assert check_srm(frame, 0.85, 0.001).passed
    assert not check_srm(frame, 0.5, 0.001).passed


def test_srm_known_value():
    chi2, p = srm_test(850, 1000, 0.85)
    assert chi2 == pytest.approx(0.0) and p == pytest.approx(1.0)


def test_imbalance_detected(frame):
    frame.loc[frame.treatment == 1, "f2"] += 1.0  # shift a covariate in one arm only
    smd = standardized_mean_differences(frame)
    assert smd["f2"] > 0.5
    res, _ = check_balance(frame, 0.1)
    assert not res.passed and "f2" in res.detail


def test_real_sample_passes(real_sample):
    rep = validate_frame(real_sample)
    assert rep.passed, rep.to_dict()["checks"]
    assert 0.84 < rep.info["treated_share"] < 0.86
