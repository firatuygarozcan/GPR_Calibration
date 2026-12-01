"""Integrity of the exported season results (skipped when a season has not been run)."""

import json

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.config import ENABLED_SEASONS, RESULTS_ROOT, TARGETS
from gpr_calibration.timeline import calibration_split


def season_dirs():
    return [RESULTS_ROOT / s for s in ENABLED_SEASONS if (RESULTS_ROOT / s / "manifest.json").exists()]


pytestmark = pytest.mark.skipif(not season_dirs(), reason="no exported season results")


@pytest.fixture(scope="module", params=[p.name for p in season_dirs()] or ["none"])
def season(request):
    out = RESULTS_ROOT / request.param
    with open(out / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    return out, manifest


def test_split_has_no_leakage(season):
    out, manifest = season
    split = manifest["split"]
    expected = calibration_split(manifest["season"])
    assert split["calibration_days"] == expected["calibration_days"]
    assert split["test_days"] == expected["test_days"]
    assert set(split["calibration_days"]) <= set(split["original_training_days"])
    assert set(split["calibration_days"]).isdisjoint(split["training_days"])
    assert set(split["test_days"]).isdisjoint(split["original_training_days"])
    test = pd.read_parquet(out / "predictions" / "test_predictions.parquet", columns=["day_of_year"])
    cal = pd.read_parquet(out / "predictions" / "calibration_predictions.parquet", columns=["day_of_year"])
    assert sorted(test["day_of_year"].unique()) == sorted(split["test_days"])
    assert sorted(cal["day_of_year"].unique()) == sorted(split["calibration_days"])


def test_predictions_keep_means_and_scale_std(season):
    out, manifest = season
    frame = pd.read_parquet(out / "predictions" / "test_predictions.parquet")
    factors = pd.read_csv(out / "calibration" / "scaling_factors.csv")
    assert frame.groupby(["simbench_step", "quantity"])["bus"].nunique().eq(len(manifest["bus_order"])).all()
    for quantity in TARGETS:
        part = frame[frame["quantity"] == quantity]
        table = factors[factors["quantity"] == quantity].set_index("bus")
        a = part["bus"].map(table["a_selected"]).to_numpy()
        np.testing.assert_allclose(part["std_cal"].to_numpy(), a * part["std_raw"].to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(part["std_cal_global"].to_numpy(),
                                   table["a_global"].iloc[0] * part["std_raw"].to_numpy(), rtol=1e-12)
        assert part["calibration_model"].nunique() == 1
        assert np.isfinite(part[["y_true", "mean", "std_raw", "std_cal"]].to_numpy()).all()


def test_correlation_matrices_are_valid_and_ordered(season):
    out, manifest = season
    labels = [f"{row['bus']}|{row['simbench_name']}" for row in manifest["bus_order"]]
    for quantity in TARGETS:
        C = pd.read_csv(out / "covariance" / f"correlation_{quantity}.csv", index_col=0)
        assert list(C.index) == labels and list(C.columns) == labels
        values = C.to_numpy(float)
        np.testing.assert_allclose(np.diag(values), 1.0, atol=1e-12)
        np.testing.assert_allclose(values, values.T, atol=1e-12)
        assert np.linalg.eigvalsh(values).min() > 0


def test_joint_metrics_and_physics_reports(season):
    out, _ = season
    joint = pd.read_csv(out / "metrics" / "joint_metrics.csv")
    assert set(joint["uncertainty_model"]) == {"raw_independent", "calibrated_independent", "calibrated_joint"}
    assert set(joint["dataset"]) == {"calibration", "test"}
    with open(out / "physical_consistency" / "physical_consistency_summary.json", encoding="utf-8") as file:
        physics = json.load(file)
    assert physics["ground_truth_ybus_check"]["passed"]
    assert physics["line_formula_check"]["passed"]
