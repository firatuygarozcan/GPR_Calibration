"""Post-hoc Student-t experiment: distribution formulas, fitting, evaluation helpers and exported results."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from gpr_calibration.student_t import distributions as dist
from gpr_calibration.student_t import evaluation as ev
from gpr_calibration.student_t.config import COVERAGE_LEVELS, ZI_SHA256, results_directory


def test_zero_injection_module_is_byte_identical_to_e902c52():
    path = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "student_t" / "zero_injection.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ZI_SHA256


@pytest.mark.parametrize("nu", [2.5, 4.0, 7.3, 30.0])
def test_t_logpdf_matches_scipy(nu):
    u = np.linspace(-8, 8, 41)
    assert np.allclose(dist.t_logpdf(u, nu), stats.t.logpdf(u, nu), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nu", [2.5, 4.0, 7.3, 30.0])
@pytest.mark.parametrize("u", [-6.0, -1.3, 0.0, 0.4, 2.7])
def test_t_crps_closed_form_matches_numerical_integration(nu, u):
    f = lambda x: (stats.t.cdf(x, nu) - (x >= u)) ** 2  # noqa: E731
    numeric = integrate.quad(f, -np.inf, u, limit=200)[0] + integrate.quad(f, u, np.inf, limit=200)[0]
    assert math.isclose(float(dist.t_crps_standard(u, nu)), numeric, rel_tol=1e-7, abs_tol=1e-9)


def test_student_t_tends_to_gaussian_for_large_nu():
    g, t = dist.Predictive("g", 1.3), dist.Predictive("t", 1.3, 1e7)
    y, mu, s = np.array([0.3, -2.0]), np.zeros(2), np.array([0.5, 2.0])
    assert np.allclose(g.nlpd(y, mu, s), t.nlpd(y, mu, s), atol=1e-6)
    assert np.allclose(g.crps(y, mu, s), t.crps(y, mu, s), atol=1e-6)
    assert math.isclose(t.sd_factor, 1.3, rel_tol=1e-6)


def test_scale_and_standard_deviation_are_distinguished():
    t = dist.Predictive("T", 0.8, 6.0)
    assert math.isclose(t.sd_factor, 0.8 * math.sqrt(6.0 / 4.0))
    draws = stats.t.rvs(6.0, size=2_000_000, random_state=np.random.default_rng(0)) * 0.8
    assert math.isclose(draws.std(), t.sd_factor, rel_tol=0.01)
    assert math.isclose(t.half_width(0.95, 1.0), 0.8 * stats.t.ppf(0.975, 6.0))
    assert dist.Predictive("G").half_width(0.95, 1.0) == 1.96  # repository convention


def test_objective_gradient_matches_finite_differences():
    z = stats.t.rvs(5.0, size=5000, random_state=np.random.default_rng(1)) * 0.9
    params = np.array([math.log(4.0), math.log(1.1)])
    value, grad = dist._t_objective(params, z)
    h = 1e-6
    numeric = [(dist._t_objective(params + h * e, z)[0] - dist._t_objective(params - h * e, z)[0]) / (2 * h)
               for e in np.eye(2)]
    assert np.allclose(grad, numeric, rtol=1e-5, atol=1e-8)
    assert math.isclose(value, np.mean(-stats.t.logpdf(z / 1.1, 6.0) + math.log(1.1)), rel_tol=1e-12)


def test_fit_recovers_known_parameters():
    z = stats.t.rvs(6.0, size=400_000, random_state=np.random.default_rng(2)) * 0.8
    fit = dist.fit_student_t(z)
    assert fit["success"] and abs(fit["nu"] - 6.0) < 0.3 and abs(fit["k"] - 0.8) < 0.01
    profile = dist.nu_profile(z, [4.0, 6.0, 9.0])
    assert min(r["objective"] for r in profile) >= fit["objective"] - 1e-9
    g = stats.norm.rvs(size=400_000, random_state=np.random.default_rng(3)) * 1.2
    assert abs(dist.fit_gaussian_scale(g) - 1.2) < 0.01
    assert dist.fit_student_t(g)["nu"] > 100  # Gaussian data -> very large nu


def test_bootstrap_observed_row_and_stack_rows():
    rng = np.random.default_rng(4)
    days = np.repeat(np.arange(6), 10)
    y, mu, sigma = rng.normal(size=(60, 3)), np.zeros((60, 3)), np.ones((60, 3))
    models = dist.build_models(1.1, 6.0, 0.9)
    scores = {n: ev.score_arrays(m, y, mu, sigma) for n, m in models.items()}
    masks = ev.scope_masks([1, 2, 3], [3])
    boot = ev.bootstrap_differences(scores, days, masks, n_rep=20)
    row = boot[(boot["scope"] == "all_buses") & (boot["comparison"] == "T - G_c") & (boot["metric"] == "nlpd")]
    assert math.isclose(row["difference"].iloc[0], scores["T"]["nlpd"].mean() - scores["G_c"]["nlpd"].mean(),
                        rel_tol=1e-12)
    parts = [(days == d, ev.subset_rows(scores["T"], days == d)) for d in range(6)]
    stacked = ev.stack_rows(parts, days)
    assert np.array_equal(stacked["nlpd"], scores["T"]["nlpd"])
    assert all(np.array_equal(stacked["inside"][lv], scores["T"]["inside"][lv]) for lv in COVERAGE_LEVELS)


# ---------------------------------------------------------------------------
# Exported results (skipped until the test stage has run)
# ---------------------------------------------------------------------------

OUT = results_directory()
results_only = pytest.mark.skipif(not (OUT / "manifest.json").exists(), reason="test stage has not been run")


@results_only
def test_frozen_parameters_and_inputs_unchanged():
    with open(OUT / "frozen_parameters.json", encoding="utf-8") as file:
        frozen = json.load(file)
    for info in frozen["inputs"].values():
        assert hashlib.sha256((OUT / info["file"]).read_bytes()).hexdigest() == info["sha256"]
    protocol = OUT.parent / "PROTOCOL.md"
    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == frozen["protocol_sha256"]
    assert frozen["parameters"]["T"]["nu"] > 2.0 and frozen["parameters"]["T"]["k"] > 0
    with open(OUT / "inputs" / "provenance.json", encoding="utf-8") as file:
        prov = json.load(file)
    checkpoint = OUT / prov["copied"]["checkpoint"]["file"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == prov["copied"]["checkpoint"]["sha256"]
    assert all(v is not False for v in prov["checks"].values())


@results_only
def test_exported_metrics_share_mean():
    import pandas as pd

    pooled = pd.read_csv(OUT / "metrics" / "test_pooled.csv")
    for _, f in pooled.groupby("scope"):
        for col in ("mae_e4", "rmse_e4", "bias_e4"):
            assert f[col].nunique() == 1
    consistency = pd.read_csv(OUT / "validation" / "source_model_b_consistency.csv")
    assert consistency["match"].all()
