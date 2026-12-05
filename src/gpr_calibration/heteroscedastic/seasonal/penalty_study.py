"""Simulation study: how should the slope penalty of the variance model be chosen?

Motivation (protocol deviation of the original winter experiment): the
selected slope penalty was the *largest* value within one standard error of
the best LODO score, and that value sat on the upper end of a truncated grid;
widening the grid moved it from 0.1 to 1.0 and shrank the slope four-fold.

This study compares penalty-selection rules on synthetic data that mimic the
structure of the five variance-model days -- 5 fit days of 96 steps and 43
buses, a common-mode error component across buses, autocorrelation in time,
an unpredictable day-level variance level and a smooth operating-condition
feature with day-to-day offsets. Generator settings are taken from the winter
*development* days only (common-mode share 0.69, daily mean z^2 0.81-1.42);
no test data enter. The estimator is the production code
(``variance_model.ResidualVarianceModel``, anchored shared slope, LODO CV).

Rules compared (penalty grid 1e-5 ... 1e2, one point per decade; 1e2 is
practically the constant model, 1e-5 practically unpenalized):

* ``cv_min``           -- penalty with the lowest mean LODO NLPD;
* ``one_se_full``      -- largest penalty within one SE of the minimum, full grid;
* ``one_se_upto_1``    -- the same with the grid truncated at 1.0;
* ``one_se_upto_0.1``  -- the same with the grid truncated at 0.1 (original winter grid);
* ``constant``         -- no slope (A);
* ``oracle``           -- the true multiplier (unattainable reference).

Score: mean NLPD on 40 fresh synthetic days (same generator), relative to the
oracle. Lower is better.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .. import variance_model as vm

LAMBDA_PATH = tuple(10.0 ** p for p in range(-5, 3))
RULES = ("cv_min", "one_se_full", "one_se_upto_1", "one_se_upto_0.1")
T_STEPS = 96
N_BUSES = 43
N_FIT_DAYS = 5
N_EVAL_DAYS = 40
COMMON_MODE_SHARE = 0.69  # winter variance-model days (error_structure.json, variance_model_days)
TIME_AR = 0.8
FEATURE_AR = 0.95
V_LAT_RATIO = 0.05  # latent share of the predictive variance is ~5 % (winter development days)
SCENARIOS = (
    # name, true slope (per feature SD), day-level log-variance SD, bus-specific slope SD
    ("no_effect", 0.0, 0.2, 0.0),
    ("weak", 0.1, 0.2, 0.0),
    ("moderate", 0.2, 0.2, 0.0),
    ("strong", 0.35, 0.2, 0.0),
    ("moderate_no_level_noise", 0.2, 0.0, 0.0),
    ("moderate_bus_heterogeneity", 0.2, 0.2, 0.1),
)
N_REPLICATES = 200
BASE_SEED = 20261206


def _ar1(rng, shape, phi):
    """Unit-variance AR(1) along the last axis."""
    innovations = rng.standard_normal(shape)
    innovations[..., 1:] *= math.sqrt(1.0 - phi ** 2)  # x_0 ~ N(0, 1): stationary start
    return lfilter([1.0], [1.0, -phi], innovations, axis=-1)


def simulate(rng, n_days, gamma, level_sd, bus_sd, bus_offsets):
    """One synthetic data set; returns e, v_lat, w0, Z_raw (T*days, B, 1), days, true w."""
    t = np.arange(T_STEPS)
    offset = rng.normal(0.0, 0.6, n_days)[:, None]
    diurnal = 0.8 * np.cos(2 * np.pi * (t - 56) / T_STEPS)[None, :]
    feature = offset + diurnal + 0.35 * _ar1(rng, (n_days, T_STEPS), FEATURE_AR)
    feature = (feature / math.sqrt(0.36 + 0.32 + 0.35 ** 2)).reshape(-1)  # ~unit SD
    w0 = np.ones(N_BUSES)
    log_m = (gamma + bus_sd * bus_offsets)[None, :] * feature[:, None]
    level = np.repeat(rng.normal(0.0, level_sd, n_days), T_STEPS)[:, None]
    w_true = w0[None, :] * np.exp(log_m + level)
    v_lat = np.full_like(w_true, V_LAT_RATIO)
    common = _ar1(rng, (n_days, T_STEPS), TIME_AR).reshape(-1)
    own = np.stack([_ar1(rng, (n_days, T_STEPS), TIME_AR).reshape(-1) for _ in range(N_BUSES)], axis=1)
    eps = math.sqrt(COMMON_MODE_SHARE) * common[:, None] + math.sqrt(1 - COMMON_MODE_SHARE) * own
    e = np.sqrt(v_lat + w_true) * eps
    Z = np.broadcast_to(feature[:, None, None], (feature.size, N_BUSES, 1)).copy()
    days = np.repeat(np.arange(n_days), T_STEPS)
    # the oracle knows the slope but not the unpredictable day level
    w_oracle = w0[None, :] * np.exp(log_m)
    return e, v_lat, w0, Z, days, w_oracle


def _choose(lams, cv_mean, per_day, rule):
    lams = np.asarray(lams)
    if rule == "cv_min":
        return float(lams[int(np.argmin(cv_mean))])
    upper = {"one_se_full": np.inf, "one_se_upto_1": 1.0, "one_se_upto_0.1": 0.1}[rule]
    allowed = np.flatnonzero(lams <= upper * (1 + 1e-12))
    best = allowed[int(np.argmin(cv_mean[allowed]))]
    diffs = per_day[allowed] - per_day[best][None, :]
    se = diffs.std(axis=1, ddof=1) / math.sqrt(per_day.shape[1])
    within = allowed[diffs.mean(axis=1) <= se]
    return float(lams[within].max())


def one_replicate(args):
    scenario, gamma, level_sd, bus_sd, rep = args
    rng = np.random.default_rng([BASE_SEED, rep, int(round(gamma * 1000)), int(round(level_sd * 1000)),
                                 int(round(bus_sd * 1000))])
    bus_offsets = rng.standard_normal(N_BUSES)
    e, v_lat, w0, Z, days, _ = simulate(rng, N_FIT_DAYS, gamma, level_sd, bus_sd, bus_offsets)
    e_new, v_new, _, Z_new, _, w_oracle = simulate(rng, N_EVAL_DAYS, gamma, level_sd, bus_sd, bus_offsets)
    per_day = []
    for lam in LAMBDA_PATH:
        spec = vm.VarianceSpec(("v_mean",), "shared", math.inf, lam_shared=lam)
        per_day.append(vm.cross_validate(spec, e, v_lat, w0, Z, days)["nlpd"].to_numpy())
    per_day = np.asarray(per_day)
    cv_mean = per_day.mean(axis=1)

    def score(w):
        nlpd, _ = vm.score_rows(e_new, v_new, w)
        return float(nlpd.mean())

    oracle = score(w_oracle)
    rows = []
    for rule in RULES:
        lam = _choose(LAMBDA_PATH, cv_mean, per_day, rule)
        model = vm.ResidualVarianceModel(vm.VarianceSpec(("v_mean",), "shared", math.inf, lam_shared=lam)).fit(
            e, v_lat, w0, Z)
        rows.append({"rule": rule, "lambda": lam, "gamma_hat": float(model.gamma[0]),
                     "nlpd_minus_oracle": score(model.residual_variance(w0, Z_new)) - oracle})
    rows.append({"rule": "constant", "lambda": math.inf, "gamma_hat": 0.0,
                 "nlpd_minus_oracle": score(np.broadcast_to(w0[None, :], e_new.shape)) - oracle})
    for row in rows:
        row.update({"scenario": scenario, "true_gamma": gamma, "level_sd": level_sd, "bus_slope_sd": bus_sd,
                    "replicate": rep})
    return rows


def run_study(n_replicates=N_REPLICATES, workers=4):
    tasks = [(name, g, l, b, r) for name, g, l, b in SCENARIOS for r in range(n_replicates)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for chunk in pool.map(one_replicate, tasks, chunksize=4) for row in chunk]
    raw = pd.DataFrame(rows)
    const = raw[raw["rule"] == "constant"].set_index(["scenario", "replicate"])["nlpd_minus_oracle"]
    raw["nlpd_minus_constant"] = raw["nlpd_minus_oracle"] - raw.set_index(["scenario", "replicate"]).index.map(const)
    summary = raw.groupby(["scenario", "true_gamma", "level_sd", "bus_slope_sd", "rule"]).agg(
        mean_nlpd_minus_oracle=("nlpd_minus_oracle", "mean"),
        se_nlpd_minus_oracle=("nlpd_minus_oracle", lambda x: x.std(ddof=1) / math.sqrt(len(x))),
        mean_nlpd_minus_constant=("nlpd_minus_constant", "mean"),
        share_worse_than_constant=("nlpd_minus_constant", lambda x: float((x > 0).mean())),
        median_lambda=("lambda", "median"),
        mean_gamma_hat=("gamma_hat", "mean"),
        n=("replicate", "size"),
    ).reset_index()
    # paired comparison of each rule with cv_min (same replicate)
    piv = raw.pivot_table(index=["scenario", "replicate"], columns="rule", values="nlpd_minus_oracle")
    paired = []
    for scenario, g in piv.groupby(level=0):
        for rule in RULES[1:] + ("constant",):
            d = g[rule] - g["cv_min"]
            paired.append({"scenario": scenario, "rule": rule, "mean_minus_cv_min": float(d.mean()),
                           "se": float(d.std(ddof=1) / math.sqrt(len(d))), "share_rule_better": float((d < 0).mean())})
    return raw, summary, pd.DataFrame(paired)
