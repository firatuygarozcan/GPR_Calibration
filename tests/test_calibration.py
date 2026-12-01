"""Variance scaling: recovery, shrinkage, selection, means untouched."""

import numpy as np

from gpr_calibration import calibration

T, B = 480, 43
DAYS = np.repeat(np.arange(5), 96)


def test_global_factor_is_the_gaussian_mle():
    z = np.random.default_rng(0).normal(0, 1.3, (T, B))
    assert np.isclose(calibration.fit_global(z), np.sqrt(np.mean(z ** 2)))
    table, summary, _ = calibration.fit_calibration(z, np.zeros((T, B)), np.ones((T, B)), DAYS, list(range(B)))
    assert abs(summary["a_global"] - 1.3) < 0.02
    assert summary["per_bus"]["shrinkage_weight"] == 0.0  # no heterogeneity -> per-bus == global
    np.testing.assert_allclose(table["a_per_bus"], summary["a_global"])
    assert summary["selection"]["selected"] == "global"


def test_heterogeneous_scales_select_per_bus():
    rng = np.random.default_rng(1)
    scales = np.exp(rng.normal(0, 0.4, B))
    z = rng.normal(size=(T, B)) * scales
    table, summary, _ = calibration.fit_calibration(z, np.zeros((T, B)), np.ones((T, B)), DAYS, list(range(B)))
    assert summary["selection"]["selected"] == "per_bus"
    assert 0.9 < summary["per_bus"]["shrinkage_weight"] <= 1.0
    assert np.corrcoef(table["a_per_bus"], scales)[0, 1] > 0.99


def test_shrinkage_pulls_towards_global():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(T, B)) * np.exp(rng.normal(0, 0.05, B))
    fit = calibration.fit_per_bus(z, DAYS)
    spread_raw = np.std(np.log(fit["a_unshrunk"]))
    spread_shrunk = np.std(np.log(fit["a"]))
    assert spread_shrunk <= spread_raw


def test_scaling_never_changes_the_mean():
    rng = np.random.default_rng(3)
    y, mu, sd = rng.normal(size=(T, B)), rng.normal(size=(T, B)), rng.uniform(0.5, 1.5, (T, B))
    table, _, _ = calibration.fit_calibration(y, mu, sd, DAYS, list(range(B)))
    z_raw = calibration.standardized_residuals(y, mu, sd)
    z_cal = calibration.standardized_residuals(y, mu, sd * table["a_selected"].to_numpy()[None, :])
    np.testing.assert_allclose(z_raw, z_cal * table["a_selected"].to_numpy()[None, :])


def test_cross_validation_holds_out_whole_days():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(T, B))
    cv = calibration.cross_validate(z, np.zeros_like(z), np.ones_like(z), DAYS)
    assert sorted(cv["held_out_day"].unique()) == list(range(5))
    assert set(cv["model"]) == {"raw", "global", "per_bus"}
