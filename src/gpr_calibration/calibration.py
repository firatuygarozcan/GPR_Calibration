"""Gaussian variance scaling ``sigma_cal = a_i * sigma`` learned on calibration days.

Model. On held-out calibration data the GP's standardized residuals
``z_it = (y_it - mu_it) / sigma_it`` should be ``N(0, 1)``. If the GP's
predictive variance is off by a constant factor per output, ``z_it ~ N(0, a_i^2)``
and the Gaussian maximum-likelihood estimate (which also minimizes the mean
NLPD on the calibration data) is ``a_i^2 = mean_t z_it^2``. Means are never
changed.

Two estimators per target:

* ``global``  one factor for all 43 buses, ``a^2 = mean_{i,t} z_it^2``;
* ``per_bus`` empirical-Bayes shrinkage of the per-bus log factors towards the
  global one. With ``g = log a_global^2`` and ``l_i = log mean_t z_it^2``::

      log a_i^2 = g + lambda * (l_i - g),       lambda = tau^2 / (tau^2 + v)

  ``v`` is the sampling variance of ``l_i``, estimated by a delete-one-day
  jackknife over the calibration days (whole days are the resampling unit, so
  the strong autocorrelation of 15-min residuals within a day is respected)
  and pooled over buses; ``tau^2 = max(0, mean_i (l_i - g)^2 - v)`` is the
  method-of-moments between-bus variance. ``tau^2 = 0`` (no detectable
  heterogeneity) gives ``lambda = 0``, i.e. the global factor.

Selection. Both estimators (and the raw GP, ``a = 1``) are compared by
leave-one-calibration-day-out cross-validation of the mean Gaussian NLPD. The
per-bus factors are selected only if their mean NLPD gain over the global
factor exceeds ``PER_BUS_SELECTION_SE`` standard errors of the paired day-wise
differences (a one-standard-error rule against overfitting five days).
Nothing in this module sees test data.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import PER_BUS_SELECTION_SE
from .scoring import gaussian_crps, gaussian_nlpd


def standardized_residuals(y, mu, sigma):
    return (np.asarray(y, float) - np.asarray(mu, float)) / np.asarray(sigma, float)


def fit_global(z):
    return float(math.sqrt(np.mean(np.asarray(z, float) ** 2)))


def _day_jackknife_variance(z, days):
    """Delete-one-day jackknife variance of ``log mean_t z_it^2`` per column."""
    unique = np.unique(days)
    n_days = len(unique)
    if n_days < 2:
        raise ValueError("The jackknife needs at least two calibration days.")
    leave_out = np.array([np.log(np.mean(z[days != day] ** 2, axis=0)) for day in unique])
    return (n_days - 1) / n_days * ((leave_out - leave_out.mean(axis=0)) ** 2).sum(axis=0)


def fit_per_bus(z, days):
    """Shrunken per-bus factors; returns a dict with all intermediate quantities."""
    z = np.asarray(z, float)
    days = np.asarray(days)
    g = math.log(np.mean(z ** 2))
    log_s2 = np.log(np.mean(z ** 2, axis=0))
    v_bus = _day_jackknife_variance(z, days)
    v = float(np.mean(v_bus))
    observed = float(np.mean((log_s2 - g) ** 2))
    tau2 = max(0.0, observed - v)
    lam = tau2 / (tau2 + v) if tau2 + v > 0 else 0.0
    log_a2 = g + lam * (log_s2 - g)
    return {
        "a": np.exp(0.5 * log_a2),
        "a_unshrunk": np.exp(0.5 * log_s2),
        "a_global": math.exp(0.5 * g),
        "shrinkage_weight": lam,
        "tau2": tau2,
        "sampling_variance_pooled": v,
        "sampling_variance_bus": v_bus,
        "between_bus_mean_square": observed,
    }


def _factors(model, z, days):
    if model == "raw":
        return np.ones(z.shape[1])
    if model == "global":
        return np.full(z.shape[1], fit_global(z))
    if model == "per_bus":
        return fit_per_bus(z, days)["a"]
    raise KeyError(model)


def cross_validate(y, mu, sigma, days, models=("raw", "global", "per_bus")):
    """Leave-one-calibration-day-out NLPD/CRPS of each scaling model (rows: held-out day x model)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    days = np.asarray(days)
    z = standardized_residuals(y, mu, sigma)
    rows = []
    for day in np.unique(days):
        train, test = days != day, days == day
        for model in models:
            a = _factors(model, z[train], days[train])
            s = sigma[test] * a[None, :]
            rows.append(
                {
                    "held_out_day": int(day),
                    "model": model,
                    "nlpd": float(gaussian_nlpd(y[test], mu[test], s).mean()),
                    "crps": float(gaussian_crps(y[test], mu[test], s).mean()),
                    "z_rms_scaled": float(np.sqrt(np.mean((z[test] / a[None, :]) ** 2))),
                }
            )
    return pd.DataFrame(rows)


def select_model(cv, threshold_se=PER_BUS_SELECTION_SE):
    """One-standard-error rule: per-bus only if its paired NLPD gain over global is clearly positive."""
    pivot = cv.pivot(index="held_out_day", columns="model", values="nlpd")
    gain = (pivot["global"] - pivot["per_bus"]).to_numpy(float)
    mean_gain = float(gain.mean())
    se = float(gain.std(ddof=1) / math.sqrt(len(gain))) if len(gain) > 1 else float("inf")
    selected = "per_bus" if mean_gain > 0 and mean_gain > threshold_se * se else "global"
    return {
        "selected": selected,
        "rule": f"per_bus if mean paired LODO NLPD gain over global > {threshold_se} SE, else global",
        "per_bus_mean_nlpd_gain": mean_gain,
        "per_bus_nlpd_gain_se": se,
        "cv_mean_nlpd": {model: float(pivot[model].mean()) for model in pivot.columns},
        "cv_mean_crps": {model: float(v) for model, v in cv.groupby("model")["crps"].mean().items()},
    }


def fit_calibration(y, mu, sigma, days, buses):
    """Fit both scaling models on the calibration days and select one; returns ``(table, summary)``."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    z = standardized_residuals(y, mu, sigma)
    a_global = fit_global(z)
    per_bus = fit_per_bus(z, np.asarray(days))
    cv = cross_validate(y, mu, sigma, days)
    selection = select_model(cv)
    a_selected = per_bus["a"] if selection["selected"] == "per_bus" else np.full(len(buses), a_global)
    table = pd.DataFrame(
        {
            "bus": [int(b) for b in buses],
            "n_calibration_points": z.shape[0],
            "z_mean": z.mean(axis=0),
            "z_rms": np.sqrt(np.mean(z ** 2, axis=0)),
            "a_unshrunk": per_bus["a_unshrunk"],
            "jackknife_var_log_a2": per_bus["sampling_variance_bus"],
            "a_global": a_global,
            "a_per_bus": per_bus["a"],
            "a_selected": a_selected,
            "selected_model": selection["selected"],
        }
    )
    unique_days = np.unique(days)
    jack = np.array([fit_global(z[np.asarray(days) != d]) for d in unique_days])
    n = len(unique_days)
    jack_se = float(math.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum()))
    summary = {
        "n_calibration_days": int(n),
        "n_calibration_timesteps": int(z.shape[0]),
        "n_outputs": int(z.shape[1]),
        "a_global": a_global,
        "a_global_jackknife_se": jack_se,
        "a_global_day_jackknife_values": jack.tolist(),
        "per_bus": {
            "shrinkage_weight": per_bus["shrinkage_weight"],
            "tau2_between_bus_log_variance": per_bus["tau2"],
            "pooled_jackknife_variance_log_a2": per_bus["sampling_variance_pooled"],
            "between_bus_mean_square_log_a2": per_bus["between_bus_mean_square"],
            "a_min": float(per_bus["a"].min()),
            "a_max": float(per_bus["a"].max()),
            "a_unshrunk_min": float(per_bus["a_unshrunk"].min()),
            "a_unshrunk_max": float(per_bus["a_unshrunk"].max()),
        },
        "selection": selection,
    }
    return table, summary, cv
