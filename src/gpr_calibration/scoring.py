"""Marginal and joint probabilistic scores for Gaussian predictive distributions.

Marginal (per bus and timestep, ``N(mu, sigma^2)``):

* MAE, RMSE, bias; central-interval coverage and width (the 95 % interval is
  ``mu +- 1.96 sigma`` with bounds counted as inside, exactly as PhI-GPR);
* standardized residual ``z = (y - mu) / sigma``: mean, std, RMS;
* NLPD ``1/2 log(2 pi sigma^2) + z^2 / 2`` and the closed-form Gaussian CRPS.

Joint (per timestep, one 43-dimensional target vector ``y_t``,
``N(mu_t, Sigma_t)`` with ``Sigma_t = D_t C D_t``):

* joint NLPD ``1/2 [d log 2 pi + log|Sigma_t| + r^T Sigma_t^-1 r]``;
* squared Mahalanobis distance ``m_t^2`` (``chi^2_d`` if the model is right),
  joint central-region coverage ``P(m^2 <= chi^2_{d, level})`` and the
  probability integral transform ``F_{chi^2_d}(m^2)``;
* energy score (Monte Carlo, common random numbers across models);
* variogram score of order ``p`` with the exact Gaussian expectation
  ``E|X_i - X_j|^p``, which is sensitive to the correlation structure.

``C = None`` means independent outputs (diagonal covariance).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

from .config import COVERAGE_LEVELS, GAUSSIAN_95_MULTIPLIER

LOG_2PI = math.log(2.0 * math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def interval_multiplier(level):
    """Gaussian central-interval half width in sigmas; 0.95 uses PhI-GPR's 1.96."""
    if abs(level - 0.95) < 1e-12:
        return GAUSSIAN_95_MULTIPLIER
    return float(stats.norm.ppf(0.5 + level / 2.0))


def gaussian_nlpd(y, mu, sigma):
    sigma = np.asarray(sigma, float)
    z = (np.asarray(y, float) - np.asarray(mu, float)) / sigma
    return 0.5 * LOG_2PI + np.log(sigma) + 0.5 * z * z


def gaussian_crps(y, mu, sigma):
    sigma = np.asarray(sigma, float)
    z = (np.asarray(y, float) - np.asarray(mu, float)) / sigma
    return sigma * (z * (2.0 * special.ndtr(z) - 1.0) + 2.0 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - INV_SQRT_PI)


def marginal_sums(y, mu, sigma, levels=COVERAGE_LEVELS):
    """Additive sufficient statistics of the marginal metrics (for pooling)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    error = mu - y
    z = (y - mu) / sigma
    sums = {
        "n": int(y.size),
        "abs_error": float(np.abs(error).sum()),
        "squared_error": float((error ** 2).sum()),
        "error": float(error.sum()),
        "z": float(z.sum()),
        "z2": float((z * z).sum()),
        "sigma": float(sigma.sum()),
        "nlpd": float(gaussian_nlpd(y, mu, sigma).sum()),
        "crps": float(gaussian_crps(y, mu, sigma).sum()),
    }
    for level in levels:
        k = interval_multiplier(level)
        lower, upper = mu - k * sigma, mu + k * sigma
        key = f"{int(round(level * 100))}"
        sums[f"covered_{key}"] = int(((y >= lower) & (y <= upper)).sum())
        sums[f"width_{key}"] = float((upper - lower).sum())
    return sums


def add_sums(left, right):
    if left is None:
        return dict(right)
    return {key: left[key] + right[key] for key in left}


def finalize_marginal(sums, levels=COVERAGE_LEVELS):
    n = sums["n"]
    if n == 0:
        return {"n_predictions": 0}
    z_mean = sums["z"] / n
    result = {
        "n_predictions": int(n),
        "mae": sums["abs_error"] / n,
        "rmse": math.sqrt(sums["squared_error"] / n),
        "bias": sums["error"] / n,
        "mean_std": sums["sigma"] / n,
        "z_mean": z_mean,
        "z_std": math.sqrt(max(sums["z2"] / n - z_mean ** 2, 0.0)),
        "z_rms": math.sqrt(sums["z2"] / n),
        "nlpd": sums["nlpd"] / n,
        "crps": sums["crps"] / n,
    }
    for level in levels:
        key = f"{int(round(level * 100))}"
        result[f"coverage_{key}"] = sums[f"covered_{key}"] / n
        result[f"mean_interval_width_{key}"] = sums[f"width_{key}"] / n
    return result


def marginal_metrics(y, mu, sigma, levels=COVERAGE_LEVELS):
    return finalize_marginal(marginal_sums(y, mu, sigma, levels), levels)


# ---------------------------------------------------------------------------
# Joint Gaussian scores
# ---------------------------------------------------------------------------


def _cholesky(C, d):
    if C is None:
        return None
    C = np.asarray(C, float)
    if C.shape != (d, d):
        raise ValueError(f"Correlation matrix has shape {C.shape}, expected {(d, d)}.")
    return np.linalg.cholesky(C)


def mahalanobis_and_logdet(y, mu, sd, C=None):
    """Squared Mahalanobis distance and ``log|Sigma_t|`` per row, ``Sigma_t = D_t C D_t``."""
    y, mu, sd = (np.atleast_2d(np.asarray(a, float)) for a in (y, mu, sd))
    d = y.shape[1]
    u = (y - mu) / sd
    logdet = 2.0 * np.log(sd).sum(axis=1)
    L = _cholesky(C, d)
    if L is None:
        m2 = (u * u).sum(axis=1)
    else:
        w = np.linalg.solve(L, u.T).T  # L w = u
        m2 = (w * w).sum(axis=1)
        logdet = logdet + 2.0 * np.log(np.diag(L)).sum()
    return m2, logdet


def joint_nlpd(y, mu, sd, C=None):
    m2, logdet = mahalanobis_and_logdet(y, mu, sd, C)
    d = np.atleast_2d(y).shape[1]
    return 0.5 * (d * LOG_2PI + logdet + m2)


def energy_score(y, mu, sd, C=None, n_samples=1000, rng=None, chunk=128, normals=None):
    """Monte Carlo energy score per row (common random numbers when ``normals`` is shared).

    ``ES = E||X - y|| - 1/2 E||X - X'||``; the second term uses the pairs
    ``(X_m, X_{m+1 mod M})`` of the same sample set.
    """
    y, mu, sd = (np.atleast_2d(np.asarray(a, float)) for a in (y, mu, sd))
    n, d = y.shape
    L = _cholesky(C, d)
    rng = np.random.default_rng(rng)
    result = np.empty(n)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        if normals is None:
            eps = rng.standard_normal((stop - start, n_samples, d))
        else:
            eps = normals[start:stop]
        corr = eps if L is None else eps @ L.T
        samples = mu[start:stop, None, :] + sd[start:stop, None, :] * corr
        term1 = np.linalg.norm(samples - y[start:stop, None, :], axis=2).mean(axis=1)
        term2 = np.linalg.norm(samples - np.roll(samples, 1, axis=1), axis=2).mean(axis=1)
        result[start:stop] = term1 - 0.5 * term2
    return result


def expected_abs_power(mean, std, p):
    """``E|D|^p`` for ``D ~ N(mean, std^2)`` (exact)."""
    std = np.asarray(std, float)
    ratio = np.asarray(mean, float) ** 2 / (2.0 * std ** 2)
    factor = std ** p * 2.0 ** (p / 2.0) * special.gamma((p + 1.0) / 2.0) / math.sqrt(math.pi)
    return factor * special.hyp1f1(-p / 2.0, 0.5, -ratio)


def variogram_score(y, mu, sd, C=None, p=0.5, chunk=512):
    """Variogram score of order ``p`` (uniform weights over all pairs ``i < j``)."""
    y, mu, sd = (np.atleast_2d(np.asarray(a, float)) for a in (y, mu, sd))
    n, d = y.shape
    i, j = np.triu_indices(d, k=1)
    rho = np.zeros(len(i)) if C is None else np.asarray(C, float)[i, j]
    result = np.empty(n)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        s_i, s_j = sd[start:stop, i], sd[start:stop, j]
        diff_var = s_i ** 2 + s_j ** 2 - 2.0 * rho * s_i * s_j
        diff_mean = mu[start:stop, i] - mu[start:stop, j]
        expected = expected_abs_power(diff_mean, np.sqrt(np.maximum(diff_var, 1e-300)), p)
        observed = np.abs(y[start:stop, i] - y[start:stop, j]) ** p
        result[start:stop] = ((observed - expected) ** 2).sum(axis=1)
    return result


def chi2_diagnostics(m2, d, levels=COVERAGE_LEVELS):
    m2 = np.asarray(m2, float)
    out = {
        "mahalanobis2_mean": float(m2.mean()),
        "mahalanobis2_expected": float(d),
        "mahalanobis2_median": float(np.median(m2)),
        "mahalanobis2_median_expected": float(stats.chi2.ppf(0.5, d)),
    }
    pit = stats.chi2.cdf(m2, d)
    for level in levels:
        out[f"joint_coverage_{int(round(level * 100))}"] = float((m2 <= stats.chi2.ppf(level, d)).mean())
    out["chi2_pit_ks_statistic"] = float(stats.kstest(pit, "uniform").statistic)
    return out


def difference_moments(mu, sd, C, pairs):
    """Mean and std of ``x_a - x_b`` for index pairs under ``N(mu, D C D)`` (``C=None``: independent)."""
    a = np.asarray([p[0] for p in pairs], int)
    b = np.asarray([p[1] for p in pairs], int)
    rho = np.zeros(len(a)) if C is None else np.asarray(C, float)[a, b]
    var = sd[:, a] ** 2 + sd[:, b] ** 2 - 2.0 * rho * sd[:, a] * sd[:, b]
    return mu[:, a] - mu[:, b], np.sqrt(np.maximum(var, 0.0))


def sample_crps(samples, y):
    """Sample-based CRPS per column: ``E|X - y| - 1/2 E|X - X'|`` (exact for the empirical distribution).

    ``samples`` has shape ``(M, ...)``, ``y`` the trailing shape.
    """
    x = np.sort(np.asarray(samples, float), axis=0)
    m = x.shape[0]
    term1 = np.abs(x - y[None]).mean(axis=0)
    weights = (2.0 * np.arange(1, m + 1) - m - 1).reshape((m,) + (1,) * (x.ndim - 1))
    term2 = (weights * x).sum(axis=0) / (m * m)  # = 1/2 E|X - X'| for the empirical distribution
    return term1 - term2
