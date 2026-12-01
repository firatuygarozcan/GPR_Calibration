"""Closed-form scores against independent references (scipy, Monte Carlo)."""

import numpy as np
from scipy import stats

from gpr_calibration import scoring


def correlation(d, seed=0):
    A = np.random.default_rng(seed).normal(size=(d, d))
    S = A @ A.T + np.eye(d)
    return S / np.sqrt(np.outer(np.diag(S), np.diag(S)))


def test_gaussian_nlpd_and_crps():
    rng = np.random.default_rng(1)
    y, mu, sd = rng.normal(size=50), rng.normal(size=50), rng.uniform(0.1, 3, 50)
    np.testing.assert_allclose(scoring.gaussian_nlpd(y, mu, sd), -stats.norm.logpdf(y, mu, sd), rtol=1e-12)
    samples = rng.normal(0.1, 0.7, 400_000)
    mc = np.mean(np.abs(samples - 0.3)) - 0.5 * np.mean(np.abs(samples - rng.permutation(samples)))
    assert abs(scoring.gaussian_crps(0.3, 0.1, 0.7) - mc) < 3e-3


def test_coverage_uses_phi_gpr_multiplier():
    assert scoring.interval_multiplier(0.95) == 1.96
    m = scoring.marginal_metrics(np.array([1.96, 1.9601]), np.zeros(2), np.ones(2))
    assert m["coverage_95"] == 0.5  # bound counts as inside


def test_joint_nlpd_matches_scipy_and_reduces_to_independent():
    d = 6
    C = correlation(d)
    rng = np.random.default_rng(2)
    y, mu, sd = rng.normal(size=(4, d)), rng.normal(size=(4, d)), rng.uniform(0.5, 2, (4, d))
    ref = [-stats.multivariate_normal(mu[i], C * np.outer(sd[i], sd[i])).logpdf(y[i]) for i in range(4)]
    np.testing.assert_allclose(scoring.joint_nlpd(y, mu, sd, C), ref, rtol=1e-10)
    np.testing.assert_allclose(scoring.joint_nlpd(y, mu, sd, None),
                               scoring.gaussian_nlpd(y, mu, sd).sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(scoring.joint_nlpd(y, mu, sd, np.eye(d)), scoring.joint_nlpd(y, mu, sd, None), rtol=1e-12)


def test_variogram_expectation_and_score():
    rng = np.random.default_rng(3)
    x = rng.normal(0.4, 0.9, 1_000_000)
    assert abs(scoring.expected_abs_power(0.4, 0.9, 0.5) - np.mean(np.abs(x) ** 0.5)) < 2e-3
    assert abs(scoring.expected_abs_power(0.4, 0.9, 1.0) - np.mean(np.abs(x))) < 2e-3
    d = 5
    C = correlation(d, 4)
    mu, sd, y = rng.normal(size=d), rng.uniform(0.5, 2, d), rng.normal(size=d)
    X = mu + (rng.normal(size=(400_000, d)) @ np.linalg.cholesky(C).T) * sd
    i, j = np.triu_indices(d, 1)
    mc = ((np.abs(y[i] - y[j]) ** 0.5 - np.mean(np.abs(X[:, i] - X[:, j]) ** 0.5, axis=0)) ** 2).sum()
    assert abs(scoring.variogram_score(y[None], mu[None], sd[None], C)[0] - mc) < 0.01 * mc + 1e-3


def test_energy_score_in_one_dimension_is_crps():
    es = scoring.energy_score(np.array([[0.3]]), np.array([[0.1]]), np.array([[0.7]]), None, n_samples=200_000, rng=2)
    assert abs(es[0] - scoring.gaussian_crps(0.3, 0.1, 0.7)) < 3e-3


def test_sample_crps_matches_closed_form():
    samples = np.random.default_rng(5).normal(0.1, 0.7, (50_000, 1))
    assert abs(scoring.sample_crps(samples, np.array([0.3]))[0] - scoring.gaussian_crps(0.3, 0.1, 0.7)) < 3e-3


def test_chi2_coverage_of_a_correct_model():
    d = 10
    C = correlation(d, 6)
    rng = np.random.default_rng(7)
    y = rng.normal(size=(20_000, d)) @ np.linalg.cholesky(C).T
    m2, _ = scoring.mahalanobis_and_logdet(y, np.zeros_like(y), np.ones_like(y), C)
    diag = scoring.chi2_diagnostics(m2, d)
    assert abs(diag["joint_coverage_95"] - 0.95) < 0.01
    assert abs(diag["mahalanobis2_mean"] - d) < 0.2
