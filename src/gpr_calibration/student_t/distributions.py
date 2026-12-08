"""Gaussian and Student-t predictive distributions on a fixed GPR mean and standard deviation.

Every distribution here has location ``mu`` (the GPR mean) and a scale proportional
to the GPR predictive standard deviation ``sigma``:

* Gaussian:  ``N(mu, (m sigma)^2)``;            scale = SD = ``m sigma``.
* Student-t: ``t_nu(mu, (m sigma)^2)``;         scale = ``m sigma``,
  SD = ``m sigma sqrt(nu / (nu - 2))`` (finite for ``nu > 2``).

Fitting uses only the standardized residuals ``z = (y - mu) / sigma``: the term
``log sigma`` of the NLPD does not depend on the parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from ..scoring import gaussian_crps, gaussian_nlpd, interval_multiplier
from .config import K_BOUNDS, K_START, NU_BOUNDS, NU_START

LOG_PI = math.log(math.pi)


# ---------------------------------------------------------------------------
# Standard Student-t (location 0, scale 1)
# ---------------------------------------------------------------------------


def t_logpdf(u, nu):
    u = np.asarray(u, float)
    return (special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0) - 0.5 * (math.log(nu) + LOG_PI)
            - 0.5 * (nu + 1.0) * np.log1p(u * u / nu))


def t_crps_standard(u, nu):
    """CRPS of the standard t_nu at observation u (Jordan, Krüger & Lerch 2019, JSS 90(12)); nu > 1."""
    u = np.asarray(u, float)
    pdf = np.exp(t_logpdf(u, nu))
    cdf = stats.t.cdf(u, nu)
    tail = (2.0 * math.sqrt(nu) / (nu - 1.0)) * math.exp(
        special.betaln(0.5, nu - 0.5) - 2.0 * special.betaln(0.5, nu / 2.0))
    return u * (2.0 * cdf - 1.0) + 2.0 * pdf * (nu + u * u) / (nu - 1.0) - tail


# ---------------------------------------------------------------------------
# Predictive distribution objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Predictive:
    """Location ``mu``, scale ``multiplier * sigma``; ``nu`` is None for a Gaussian."""

    name: str
    multiplier: float = 1.0
    nu: float | None = None

    @property
    def is_t(self):
        return self.nu is not None

    @property
    def sd_factor(self):
        """Predictive SD / sigma."""
        if self.is_t:
            return self.multiplier * math.sqrt(self.nu / (self.nu - 2.0))
        return self.multiplier

    def scale(self, sigma):
        return self.multiplier * np.asarray(sigma, float)

    def sd(self, sigma):
        return self.sd_factor * np.asarray(sigma, float)

    def nlpd(self, y, mu, sigma):
        s = self.scale(sigma)
        if not self.is_t:
            return gaussian_nlpd(y, mu, s)
        u = (np.asarray(y, float) - np.asarray(mu, float)) / s
        return -t_logpdf(u, self.nu) + np.log(s)

    def crps(self, y, mu, sigma):
        s = self.scale(sigma)
        if not self.is_t:
            return gaussian_crps(y, mu, s)
        u = (np.asarray(y, float) - np.asarray(mu, float)) / s
        return s * t_crps_standard(u, self.nu)

    def quantile_multiplier(self, level):
        """Half width of the central ``level`` interval in units of the *scale*."""
        if not self.is_t:
            return interval_multiplier(level)  # repository convention: 1.96 at 95 %
        return float(stats.t.ppf(0.5 + level / 2.0, self.nu))

    def half_width(self, level, sigma):
        return self.quantile_multiplier(level) * self.scale(sigma)

    def pit(self, y, mu, sigma):
        u = (np.asarray(y, float) - np.asarray(mu, float)) / self.scale(sigma)
        return stats.t.cdf(u, self.nu) if self.is_t else special.ndtr(u)

    def exceedance(self, q):
        """Predicted P(|y - mu| / sigma > q)."""
        u = q / self.multiplier
        return float(2.0 * (stats.t.sf(u, self.nu) if self.is_t else stats.norm.sf(u)))

    def density_z(self, z):
        """Predicted density of z = (y - mu) / sigma."""
        u = np.asarray(z, float) / self.multiplier
        base = np.exp(t_logpdf(u, self.nu)) if self.is_t else stats.norm.pdf(u)
        return base / self.multiplier

    def as_dict(self):
        return {"name": self.name, "family": "student_t" if self.is_t else "gaussian",
                "scale_multiplier": float(self.multiplier), "nu": None if self.nu is None else float(self.nu),
                "predictive_sd_multiplier": float(self.sd_factor)}


# ---------------------------------------------------------------------------
# Fitting on standardized residuals
# ---------------------------------------------------------------------------


def fit_gaussian_scale(z):
    """Global Gaussian scale c minimizing mean NLPD of N(0, c^2) on z: c^2 = mean(z^2)."""
    z = np.asarray(z, float).ravel()
    return float(math.sqrt(np.mean(z * z)))


def _t_objective(params, z):
    """Mean of -log f_nu(z / k) + log k, and its gradient in (a, b) with nu = 2 + e^a, k = e^b."""
    a, b = params
    nu, k = 2.0 + math.exp(a), math.exp(b)
    u = z / k
    u2 = u * u
    log1p = np.log1p(u2 / nu)
    value = -(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * (math.log(nu) + LOG_PI)) \
        + 0.5 * (nu + 1) * log1p.mean() + b
    d_nu = -(0.5 * special.digamma((nu + 1) / 2) - 0.5 * special.digamma(nu / 2) - 0.5 / nu) \
        + 0.5 * log1p.mean() - 0.5 * (nu + 1) * np.mean(u2 / (nu * nu + nu * u2))
    d_b = 1.0 - (nu + 1) * np.mean(u2 / (nu + u2))
    return float(value), np.array([d_nu * (nu - 2.0), d_b])


def t_objective(nu, k, z):
    z = np.asarray(z, float).ravel()
    return _t_objective((math.log(nu - 2.0), math.log(k)), z)[0]


def fit_student_t(z, nu_start=NU_START, k_start=K_START):
    """(nu, k) minimizing mean Student-t NLPD of z / k (plus log k); L-BFGS-B in (log(nu - 2), log k)."""
    z = np.asarray(z, float).ravel()
    bounds = [(math.log(NU_BOUNDS[0] - 2.0), math.log(NU_BOUNDS[1] - 2.0)),
              (math.log(K_BOUNDS[0]), math.log(K_BOUNDS[1]))]
    result = optimize.minimize(_t_objective, [math.log(nu_start - 2.0), math.log(k_start)], args=(z,),
                               jac=True, method="L-BFGS-B", bounds=bounds)
    nu, k = 2.0 + math.exp(result.x[0]), math.exp(result.x[1])
    at_bound = {"nu_lower": abs(result.x[0] - bounds[0][0]) < 1e-6, "nu_upper": abs(result.x[0] - bounds[0][1]) < 1e-6,
                "k_lower": abs(result.x[1] - bounds[1][0]) < 1e-6, "k_upper": abs(result.x[1] - bounds[1][1]) < 1e-6}
    return {"nu": nu, "k": k, "objective": float(result.fun), "success": bool(result.success),
            "message": str(result.message), "n_iterations": int(result.nit), "at_bound": at_bound,
            "gradient_norm": float(np.linalg.norm(result.jac))}


def nu_profile(z, grid):
    """Profile of the mean Student-t objective over nu (k re-optimized for each nu)."""
    z = np.asarray(z, float).ravel()
    rows = []
    for nu in grid:
        res = optimize.minimize_scalar(lambda b: _t_objective((math.log(nu - 2.0), b), z)[0],
                                       bounds=(math.log(K_BOUNDS[0]), math.log(K_BOUNDS[1])), method="bounded",
                                       options={"xatol": 1e-10})
        rows.append({"nu": float(nu), "k": float(math.exp(res.x)), "objective": float(res.fun)})
    return rows


def build_models(c, nu, k):
    return {"G": Predictive("G", 1.0), "G_c": Predictive("G_c", float(c)), "T": Predictive("T", float(k), float(nu))}
