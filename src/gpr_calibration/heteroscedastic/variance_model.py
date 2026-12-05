"""Post-hoc input-dependent residual variance for a frozen GP.

Predictive distribution of bus ``i`` at timestep ``t`` (physical units):

    y_it ~ N(mu_it, v_lat,it + w_i(x_t))

``mu`` and ``v_lat`` come from the frozen GP and are never changed. The
residual variance replaces the GP's constant ``w0_i`` (it is not added on top):

    w_i(x_t) = w0_i * exp(eta_it),      eta_it = c_i + z_it^T (gamma + delta_i)

* ``z_it``: operating-condition features computed from the inference-time
  inputs, standardized with the training fold's mean/std and, at prediction,
  clipped to the training fold's observed range (no log-linear extrapolation
  beyond the support of the variance-model data);
* ``c_i``: bus intercept, the log multiplier of ``w0_i`` at average conditions;
* ``gamma``: operating-condition coefficients shared by all buses;
* ``delta_i``: bus-specific deviations from ``gamma``.

The parameterization ``log w_i = log w0_i + c_i + ...`` contains both
formulations of the experiment: with an unpenalized intercept the model is the
*direct* log-linear variance regression ``log w_i = b_i + z^T beta_i`` (Harvey
1976), because ``log w0_i`` is only an offset; with a ridge penalty on ``c_i``
it is the *anchored* multiplicative adjustment, a MAP estimate under a
Gaussian prior centred on the GP's own training estimate ``w0_i``; with ``c_i``
fixed at 0 the level of ``w0_i`` is kept exactly and only the shape changes.
The intercept penalty therefore interpolates continuously between the two
formulations and is selected by day-blocked cross-validation.

Objective (minimized; ``N`` observations, ``B`` buses)::

    J = mean_{t,i} 1/2 [log(v_lat + w) + e^2 / (v_lat + w)]
        + lam_int mean_i c_i^2 + lam_shared |gamma|^2 + lam_dev mean_i |delta_i|^2

i.e. the Gaussian negative log predictive density of the *total* variance,
so the latent variance is accounted for exactly (squared errors are never
treated as variance observations and ``v_lat`` is never subtracted from
them). ``exp`` keeps ``w`` positive. The mean is fixed, so the learned ``w``
also absorbs systematic (conditional-bias) errors.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import scipy.optimize

LOG_2PI = math.log(2.0 * math.pi)
INTERCEPT_BOUND = math.log(1e6)  # |c_i| <= log(1e6): numerical safeguard, reported if active
STRUCTURES = ("constant", "shared", "partial", "independent")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

# name -> (description, bus_specific)
FEATURE_DEFINITIONS = {
    "p_sum": ("sum of the measured active powers (MW, consumption positive)", False),
    "q_sum": ("sum of the measured reactive powers (Mvar)", False),
    "v_mean": ("mean of the measured voltage magnitudes (p.u.)", False),
    "v_spread": ("max - min of the measured voltage magnitudes (p.u.); voltage dispersion", False),
    "p_min": ("minimum measured active power (MW); local export / reverse-flow indicator", False),
    "log_v_lat": ("log latent GP variance of the bus (input-space novelty; model-derived)", True),
}


def operating_features(X, roles):
    """Inference-time features per timestep from the (noisy) physical measurement columns only."""
    physical = roles[roles["role"] == "physical_measurement"]
    p_cols = physical.loc[physical["quantity"] == "p_mw", "column"].tolist()
    q_cols = physical.loc[physical["quantity"] == "q_mvar", "column"].tolist()
    v_cols = physical.loc[physical["quantity"] == "vm_pu", "column"].tolist()
    P, Q, V = X[p_cols].to_numpy(float), X[q_cols].to_numpy(float), X[v_cols].to_numpy(float)
    return pd.DataFrame({
        "p_sum": P.sum(axis=1),
        "q_sum": Q.sum(axis=1),
        "v_mean": V.mean(axis=1),
        "v_spread": V.max(axis=1) - V.min(axis=1),
        "p_min": P.min(axis=1),
    }, index=X.index)


def feature_tensor(names, operating, v_lat):
    """``(T, B, k)`` raw feature tensor (time-only features broadcast over buses)."""
    T, B = v_lat.shape
    Z = np.empty((T, B, len(names)))
    for j, name in enumerate(names):
        if name == "log_v_lat":
            Z[:, :, j] = np.log(np.maximum(v_lat, 1e-300))
        else:
            Z[:, :, j] = np.asarray(operating[name], float)[:, None]
    return Z


@dataclass
class FeatureTransform:
    """Standardization (and clipping range) fitted on training rows only."""

    names: tuple
    center: np.ndarray = field(default=None, repr=False)  # (B, k) per-bus centre (equal over buses if time-only)
    scale: np.ndarray = field(default=None, repr=False)  # (k,)
    low: np.ndarray = field(default=None, repr=False)  # (B, k) raw minimum of the training rows
    high: np.ndarray = field(default=None, repr=False)

    def fit(self, Z):
        k = Z.shape[2]
        B = Z.shape[1]
        self.center = np.empty((B, k))
        self.scale = np.empty(k)
        for j, name in enumerate(self.names):
            bus_specific = FEATURE_DEFINITIONS[name][1]
            if bus_specific:
                self.center[:, j] = Z[:, :, j].mean(axis=0)
                resid = Z[:, :, j] - self.center[None, :, j]
            else:
                self.center[:, j] = Z[:, 0, j].mean()
                resid = Z[:, 0, j] - self.center[0, j]
            sd = float(np.sqrt(np.mean(resid ** 2)))
            self.scale[j] = sd if sd > 0 else 1.0
        self.low = Z.min(axis=0)
        self.high = Z.max(axis=0)
        return self

    def transform(self, Z, clip=True):
        Zc = np.clip(Z, self.low[None], self.high[None]) if clip else Z
        return (Zc - self.center[None]) / self.scale[None, None, :]

    def clipped_fraction(self, Z):
        if Z.shape[2] == 0:
            return np.zeros(0)
        outside = (Z < self.low[None]) | (Z > self.high[None])
        return outside.reshape(-1, Z.shape[2]).mean(axis=0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VarianceSpec:
    features: tuple = ()
    structure: str = "constant"  # constant | shared | partial | independent
    lam_int: float = 0.0  # 0: direct (free intercept); inf: intercept fixed at 0 (level of w0 kept)
    lam_shared: float = 0.0
    lam_dev: float = 0.0
    clip: bool = True

    def __post_init__(self):
        if self.structure not in STRUCTURES:
            raise ValueError(self.structure)
        if (self.structure == "constant") != (len(self.features) == 0):
            raise ValueError("A constant model has no features and a feature model has features.")

    @property
    def intercept_mode(self):
        if self.lam_int == 0:
            return "direct"
        if math.isinf(self.lam_int):
            return "anchored_fixed_level"
        return "anchored"

    def label(self):
        feats = "+".join(self.features) if self.features else "none"
        lam = "inf" if math.isinf(self.lam_int) else f"{self.lam_int:g}"
        parts = [f"{self.structure}", f"features={feats}", f"lam_int={lam}"]
        if self.structure in ("shared", "partial"):
            parts.append(f"lam_shared={self.lam_shared:g}")
        if self.structure in ("partial", "independent"):
            parts.append(f"lam_dev={self.lam_dev:g}")
        return "|".join(parts)

    def complexity(self):
        """Ordering key for the one-SE rule (smaller = simpler)."""
        k = len(self.features)
        rank = {"constant": 0, "shared": 1, "partial": 2, "independent": 3}[self.structure]
        stiffness = -math.log10(self.lam_shared + 1e-12) if self.structure in ("shared", "partial") else 0.0
        stiffness += -math.log10(self.lam_dev + 1e-12) if self.structure in ("partial", "independent") else 0.0
        return (rank, k, stiffness)

    def as_dict(self):
        d = asdict(self)
        d["features"] = list(self.features)
        d["intercept_mode"] = self.intercept_mode
        d["label"] = self.label()
        return d


def nlpd_terms(e2, v):
    return 0.5 * (LOG_2PI + np.log(v) + e2 / v)


class ResidualVarianceModel:
    """Fit/predict ``w_i(x)`` for one spec; arrays are ``(T, B)`` in physical units."""

    def __init__(self, spec: VarianceSpec):
        self.spec = spec
        self.transform = None
        self.c = None
        self.gamma = None
        self.delta = None
        self.result = None

    # -- parameter packing -------------------------------------------------

    def _layout(self, B, k):
        s = self.spec
        free_c = not math.isinf(s.lam_int)
        has_gamma = s.structure in ("shared", "partial")
        has_delta = s.structure in ("partial", "independent")
        sizes = {"c": B if free_c else 0, "gamma": k if has_gamma else 0, "delta": B * k if has_delta else 0}
        return sizes

    def _unpack(self, theta, B, k):
        sizes = self._layout(B, k)
        i = 0
        c = theta[i:i + sizes["c"]] if sizes["c"] else np.zeros(B)
        i += sizes["c"]
        gamma = theta[i:i + sizes["gamma"]] if sizes["gamma"] else np.zeros(k)
        i += sizes["gamma"]
        delta = theta[i:i + sizes["delta"]].reshape(B, k) if sizes["delta"] else np.zeros((B, k))
        return c, gamma, delta

    # -- fitting -------------------------------------------------------------

    def objective_function(self, e, v_lat, w0, Z_raw):
        """Penalized mean Gaussian NLL (up to an additive constant) and its gradient, ``f(theta) -> (value, grad)``.

        Fits the feature standardization on these rows (``self.transform``).
        The latent variance enters every term: ``v = v_lat + w0 * exp(eta)``;
        the objective is expressed in units of ``w0`` (``a = v_lat/w0``,
        ``r2 = e^2/w0``), which shifts it by the constant ``mean(log w0)/2``.
        """
        s = self.spec
        e2 = np.asarray(e, float) ** 2
        T, B = e2.shape
        k = Z_raw.shape[2]
        self.transform = FeatureTransform(tuple(s.features)).fit(Z_raw) if k else None
        Z = self.transform.transform(Z_raw, clip=False) if k else np.zeros((T, B, 0))
        a = v_lat / w0[None, :]
        r2 = e2 / w0[None, :]
        n = T * B
        sizes = self._layout(B, k)
        lam_int = 0.0 if math.isinf(s.lam_int) else s.lam_int

        def objective(theta):
            c, gamma, delta = self._unpack(theta, B, k)
            slope = gamma[None, :] + delta  # (B, k)
            eta = c[None, :] + np.einsum("tbk,bk->tb", Z, slope)
            m = np.exp(eta)
            v = a + m
            value = 0.5 * np.sum(np.log(v) + r2 / v) / n
            g = 0.5 * m / v * (1.0 - r2 / v) / n  # dJ/deta
            value += lam_int * np.sum(c ** 2) / B + s.lam_shared * np.sum(gamma ** 2) + s.lam_dev * np.sum(delta ** 2) / B
            grads = []
            if sizes["c"]:
                grads.append(g.sum(axis=0) + 2 * lam_int * c / B)
            gz = np.einsum("tb,tbk->bk", g, Z) if k else np.zeros((B, 0))
            if sizes["gamma"]:
                grads.append(gz.sum(axis=0) + 2 * s.lam_shared * gamma)
            if sizes["delta"]:
                grads.append((gz + 2 * s.lam_dev * delta / B).ravel())
            return value, (np.concatenate(grads) if grads else np.zeros(0))

        return objective, sizes, (B, k)

    def fit(self, e, v_lat, w0, Z_raw):
        objective, sizes, (B, k) = self.objective_function(e, v_lat, w0, Z_raw)
        n_par = sum(sizes.values())
        if n_par == 0:
            theta = np.zeros(0)
            self.result = {"success": True, "n_iterations": 0, "objective": float(objective(theta)[0])}
        else:
            bounds = [(-INTERCEPT_BOUND, INTERCEPT_BOUND)] * sizes["c"] + [(None, None)] * (sizes["gamma"] + sizes["delta"])
            res = scipy.optimize.minimize(objective, np.zeros(n_par), jac=True, method="L-BFGS-B", bounds=bounds,
                                          options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-9})
            theta = res.x
            self.result = {"success": bool(res.success), "n_iterations": int(res.nit), "objective": float(res.fun),
                           "message": str(res.message)}
        self.c, self.gamma, self.delta = self._unpack(theta, B, k)
        self.result["intercept_at_bound"] = int(np.sum(np.abs(self.c) >= INTERCEPT_BOUND - 1e-8))
        self.result["n_parameters"] = int(n_par)
        return self

    # -- prediction ------------------------------------------------------------

    def log_multiplier(self, Z_raw, clip=None):
        clip = self.spec.clip if clip is None else clip
        T, B = Z_raw.shape[:2]
        eta = np.broadcast_to(self.c[None, :], (T, B)).copy()
        if Z_raw.shape[2]:
            Z = self.transform.transform(Z_raw, clip=clip)
            eta += np.einsum("tbk,bk->tb", Z, self.gamma[None, :] + self.delta)
        return eta

    def residual_variance(self, w0, Z_raw, clip=None):
        return w0[None, :] * np.exp(self.log_multiplier(Z_raw, clip))

    def coefficients(self, bus_ids):
        rows = []
        k = len(self.spec.features)
        for b, bus in enumerate(bus_ids):
            row = {"bus": int(bus), "intercept_c": float(self.c[b]), "multiplier_at_mean_conditions": float(np.exp(self.c[b]))}
            for j, name in enumerate(self.spec.features):
                row[f"slope_{name}"] = float(self.gamma[j] + self.delta[b, j])
                row[f"shared_slope_{name}"] = float(self.gamma[j])
                row[f"deviation_{name}"] = float(self.delta[b, j])
            rows.append(row)
        return pd.DataFrame(rows), k


# ---------------------------------------------------------------------------
# Day-blocked cross-validation
# ---------------------------------------------------------------------------


def score_rows(e, v_lat, w):
    """Per-row mean NLPD and CRPS over buses (physical units)."""
    from ..scoring import gaussian_crps

    v = v_lat + w
    nlpd = nlpd_terms(np.asarray(e, float) ** 2, v)
    crps = gaussian_crps(np.asarray(e, float), 0.0, np.sqrt(v))
    return nlpd, crps


def cross_validate(spec, e, v_lat, w0, Z_raw, days, clip=None):
    """Leave-one-day-out CV; returns one row per held-out day (means over buses and timesteps)."""
    rows = []
    for day in np.unique(days):
        train, test = days != day, days == day
        model = ResidualVarianceModel(spec).fit(e[train], v_lat[train], w0, Z_raw[train])
        w = model.residual_variance(w0, Z_raw[test], clip=clip)
        nlpd, crps = score_rows(e[test], v_lat[test], w)
        clipped = model.transform.clipped_fraction(Z_raw[test]) if model.transform is not None else np.zeros(0)
        rows.append({"held_out_day": int(day), "nlpd": float(nlpd.mean()), "crps": float(crps.mean()),
                     "z_rms": float(np.sqrt(np.mean(e[test] ** 2 / (v_lat[test] + w)))),
                     "mean_log_multiplier": float(np.mean(np.log(w / w0[None, :]))),
                     "max_clipped_fraction": float(clipped.max()) if clipped.size else 0.0,
                     "converged": model.result["success"],
                     "intercepts_at_bound": model.result["intercept_at_bound"]})
    return pd.DataFrame(rows)


def original_rows(e, v_lat, w0, days):
    """Per-day scores of the unchanged GP (w = w0), for reference in the CV tables."""
    rows = []
    for day in np.unique(days):
        test = days == day
        nlpd, crps = score_rows(e[test], v_lat[test], np.broadcast_to(w0[None, :], e[test].shape))
        rows.append({"held_out_day": int(day), "nlpd": float(nlpd.mean()), "crps": float(crps.mean()),
                     "z_rms": float(np.sqrt(np.mean(e[test] ** 2 / (v_lat[test] + w0[None, :]))))})
    return pd.DataFrame(rows)


def summarize_cv(per_day, reference=None):
    """Mean CV scores, and paired day-wise differences to ``reference`` (per-day frame)."""
    out = {"cv_nlpd": float(per_day["nlpd"].mean()), "cv_crps": float(per_day["crps"].mean()),
           "cv_z_rms": float(per_day["z_rms"].mean())}
    if reference is not None:
        merged = per_day.merge(reference, on="held_out_day", suffixes=("", "_ref"))
        for score in ("nlpd", "crps"):
            diff = merged[score] - merged[f"{score}_ref"]
            out[f"cv_{score}_diff"] = float(diff.mean())
            out[f"cv_{score}_diff_se"] = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan")
            out[f"cv_{score}_days_better"] = int((diff < 0).sum())
    return out


def one_se_choice(table, per_day_frames, score="nlpd"):
    """Best spec by mean CV score; then the simplest spec within one SE (paired day-wise) of it."""
    best_label = table.loc[table[f"cv_{score}"].idxmin(), "label"]
    best = per_day_frames[best_label].set_index("held_out_day")[score]
    within = []
    for label, frame in per_day_frames.items():
        diff = frame.set_index("held_out_day")[score] - best
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        if float(diff.mean()) <= se:
            within.append(label)
    candidates = table[table["label"].isin(within)].copy()
    candidates = candidates.sort_values(["complexity_rank", "n_features", "stiffness", f"cv_{score}"])
    return best_label, candidates.iloc[0]["label"], within


def spec_grid_constant(lam_grid):
    return [VarianceSpec((), "constant", lam) for lam in lam_grid]


def spec_grid_features(feature_sets, lam_int, shared_lams, partial_lams, independent_lams):
    specs = []
    for feats in feature_sets:
        feats = tuple(feats)
        for ls in shared_lams:
            specs.append(VarianceSpec(feats, "shared", lam_int, lam_shared=ls))
        for ls, ld in itertools.product(*partial_lams):
            specs.append(VarianceSpec(feats, "partial", lam_int, lam_shared=ls, lam_dev=ld))
        for ld in independent_lams:
            specs.append(VarianceSpec(feats, "independent", lam_int, lam_dev=ld))
    return specs
