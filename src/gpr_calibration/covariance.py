"""Cross-bus residual correlation and the calibrated joint predictive covariance.

For one target (|V| or theta_rel) the calibrated standardized residuals of the
calibration days, ``u_it = (y_it - mu_it) / (a_i sigma_it)``, are used to
estimate one constant 43 x 43 correlation matrix ``C``:

1. every column is scaled to unit mean square on the calibration data, so the
   second-moment matrix ``R = U^T U / n`` has a unit diagonal (residual means are
   *not* removed: the predictive distribution keeps the GP mean, so the joint
   model must describe ``E[u u^T]`` about zero);
2. Ledoit-Wolf shrinkage (``sklearn.covariance.LedoitWolf(assume_centered=True)``)
   towards the scaled identity, which here is exactly ``C = (1 - delta) R + delta I``;
3. Ledoit-Wolf treats the rows as independent, but 15-min residuals are strongly
   autocorrelated within a day, so the effective sample size is smaller than
   ``n``. As a guard the shrinkage intensity is also chosen by leave-one-day-out
   cross-validation of the joint Gaussian log score over ``delta`` in
   ``CORRELATION_CV_GRID``; the final intensity is the larger of the two
   (the more conservative one);
4. the result is symmetrized, its eigenvalues are floored at
   ``CORRELATION_MIN_EIGENVALUE`` and it is rescaled to a unit diagonal, which
   keeps it a valid, positive-definite correlation matrix.

The joint predictive covariance at timestep ``t`` is ``Sigma_t = D_t C D_t``
with ``D_t = diag(a_i sigma_it)``; its diagonal equals the calibrated marginal
variances, so the joint layer never changes a marginal distribution. Rows and
columns follow the experiment bus order (the GP output order).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .config import CORRELATION_CV_GRID, CORRELATION_MIN_EIGENVALUE
from .scoring import joint_nlpd


def unit_second_moment(u):
    scale = np.sqrt(np.mean(np.asarray(u, float) ** 2, axis=0))
    return np.asarray(u, float) / scale, scale


def second_moment_correlation(x):
    x = np.asarray(x, float)
    R = x.T @ x / x.shape[0]
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def shrink(R, delta):
    return (1.0 - float(delta)) * R + float(delta) * np.eye(R.shape[0])


def make_valid_correlation(C, min_eigenvalue=CORRELATION_MIN_EIGENVALUE):
    """Symmetric, unit diagonal, eigenvalues >= ``min_eigenvalue`` (before rescaling)."""
    C = 0.5 * (np.asarray(C, float) + np.asarray(C, float).T)
    values, vectors = np.linalg.eigh(C)
    clipped = int((values < min_eigenvalue).sum())
    values = np.maximum(values, min_eigenvalue)
    C = (vectors * values) @ vectors.T
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    np.linalg.cholesky(C)  # raises if not positive definite
    return C, clipped


def ledoit_wolf_intensity(u):
    x, _ = unit_second_moment(u)
    lw = LedoitWolf(assume_centered=True).fit(x)
    return float(lw.shrinkage_)


def cv_shrinkage(u, days, grid=CORRELATION_CV_GRID):
    """Leave-one-day-out joint NLPD of standardized residuals for each shrinkage intensity."""
    u = np.asarray(u, float)
    days = np.asarray(days)
    rows = []
    for day in np.unique(days):
        train, test = days != day, days == day
        x_train, scale = unit_second_moment(u[train])
        R = second_moment_correlation(x_train)
        x_test = u[test] / scale
        zeros = np.zeros_like(x_test)
        ones = np.ones_like(x_test)
        for delta in grid:
            C, _ = make_valid_correlation(shrink(R, delta))
            score = joint_nlpd(x_test, zeros, ones, C)
            rows.append({"held_out_day": int(day), "delta": float(delta), "joint_nlpd": float(score.mean())})
    frame = pd.DataFrame(rows)
    mean = frame.groupby("delta")["joint_nlpd"].mean()
    return frame, float(mean.idxmin())


def estimate_correlation(u, days):
    """Regularized residual correlation matrix and its diagnostics."""
    u = np.asarray(u, float)
    x, scale = unit_second_moment(u)
    R = second_moment_correlation(x)
    delta_lw = ledoit_wolf_intensity(u)
    cv, delta_cv = cv_shrinkage(u, days)
    delta = max(delta_lw, delta_cv)
    C, clipped = make_valid_correlation(shrink(R, delta))
    eig = np.linalg.eigvalsh(C)
    off = C[~np.eye(C.shape[0], dtype=bool)]
    summary = {
        "estimator": "Ledoit-Wolf shrinkage of the unit-second-moment residual correlation, "
        "intensity floored by leave-one-day-out CV",
        "n_samples": int(u.shape[0]),
        "n_outputs": int(u.shape[1]),
        "delta_ledoit_wolf": delta_lw,
        "delta_cv_optimum": delta_cv,
        "delta_used": delta,
        "delta_source": "ledoit_wolf" if delta_lw >= delta_cv else "cross_validation",
        "eigenvalues_clipped": clipped,
        "min_eigenvalue": float(eig.min()),
        "max_eigenvalue": float(eig.max()),
        "condition_number": float(eig.max() / eig.min()),
        "max_abs_diagonal_deviation": float(np.max(np.abs(np.diag(C) - 1.0))),
        "symmetric": bool(np.array_equal(C, C.T)),
        "off_diagonal": {
            "min": float(off.min()),
            "median": float(np.median(off)),
            "mean": float(off.mean()),
            "max": float(off.max()),
            "share_above_0_9": float((off > 0.9).mean()),
        },
        "column_rms_calibrated_residuals": {"min": float(scale.min()), "max": float(scale.max())},
    }
    return C, R, summary, cv


def joint_covariance(std_cal_row, C):
    """``Sigma_t = D_t C D_t`` for one timestep (``std_cal_row``: calibrated stds in bus order)."""
    d = np.asarray(std_cal_row, float)
    return C * np.outer(d, d)


def correlation_frame(C, buses, bus_names):
    labels = [f"{int(b)}|{bus_names[int(b)]}" for b in buses]
    return pd.DataFrame(C, index=pd.Index(labels, name="bus"), columns=labels)
