"""Residual correlation: validity, bus order, marginal preservation, Ledoit-Wolf intensity."""

import numpy as np
from sklearn.covariance import LedoitWolf

from gpr_calibration import covariance

T, B = 480, 43
DAYS = np.repeat(np.arange(5), 96)


def correlated_residuals(seed=0, rho=0.9):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(rho * np.ones((B, B)) + (1 - rho) * np.eye(B))
    return (rng.normal(size=(T, B)) @ L.T) * rng.uniform(0.8, 1.2, B)


def test_estimate_is_a_valid_correlation_matrix():
    C, R, summary, _ = covariance.estimate_correlation(correlated_residuals(), DAYS)
    assert C.shape == (B, B)
    np.testing.assert_array_equal(np.diag(C), np.ones(B))
    np.testing.assert_array_equal(C, C.T)
    assert np.linalg.eigvalsh(C).min() > 0
    np.linalg.cholesky(C)
    assert summary["delta_used"] == max(summary["delta_ledoit_wolf"], summary["delta_cv_optimum"])


def test_ledoit_wolf_intensity_equals_sklearn():
    u = correlated_residuals(1)
    x = u / np.sqrt(np.mean(u ** 2, axis=0))
    assert covariance.ledoit_wolf_intensity(u) == LedoitWolf(assume_centered=True).fit(x).shrinkage_
    lw = LedoitWolf(assume_centered=True).fit(x)
    R = covariance.second_moment_correlation(x)
    np.testing.assert_allclose(lw.covariance_, covariance.shrink(R, lw.shrinkage_), atol=1e-12)


def test_bus_order_is_preserved_under_permutation():
    u = correlated_residuals(2, rho=0.5)
    perm = np.random.default_rng(3).permutation(B)
    C, _, _, _ = covariance.estimate_correlation(u, DAYS)
    C_perm, _, _, _ = covariance.estimate_correlation(u[:, perm], DAYS)
    np.testing.assert_allclose(C_perm, C[np.ix_(perm, perm)], atol=1e-10)


def test_joint_covariance_keeps_calibrated_marginals():
    C, _, _, _ = covariance.estimate_correlation(correlated_residuals(4), DAYS)
    std = np.random.default_rng(5).uniform(1e-4, 1e-3, B)
    sigma = covariance.joint_covariance(std, C)
    np.testing.assert_allclose(np.diag(sigma), std ** 2, rtol=1e-14)
    np.linalg.cholesky(sigma)


def test_eigenvalue_floor_repairs_singular_input():
    R = np.ones((B, B))  # rank one
    C, clipped = covariance.make_valid_correlation(R, 1e-6)
    assert clipped > 0
    np.testing.assert_allclose(np.diag(C), 1.0)
    np.linalg.cholesky(C)
