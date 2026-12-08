"""Scores, calibration tables, bootstrap, tails and PIT for the predictive distributions G, G_c and T."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    COMPARISONS,
    COVERAGE_LEVELS,
    EXCEEDANCE_THRESHOLDS,
    PIT_BINS,
    RELIABILITY_LEVELS,
    SCOPES,
)

E4 = 1e4  # p.u. -> 1e-4 p.u.


def scope_masks(bus_order, measured_buses):
    measured = np.isin(np.asarray(bus_order), list(measured_buses))
    return {"all_buses": np.ones_like(measured, bool), "unmeasured": ~measured, "measured": measured}


def level_key(level):
    return f"{100 * level:g}".replace(".", "_")


def score_arrays(model, y, mu, sigma, levels=COVERAGE_LEVELS):
    """Per-prediction NLPD, CRPS, interval membership (bounds inside) and SD."""
    error = np.abs(y - mu)
    half = {lv: model.half_width(lv, sigma) for lv in levels}
    return {
        "nlpd": model.nlpd(y, mu, sigma),
        "crps": model.crps(y, mu, sigma),
        "half": half,
        "inside": {lv: error <= half[lv] for lv in levels},
        "sd": model.sd(sigma),
    }


def subset_rows(s, rows):
    return {k: ({lv: a[rows] for lv, a in v.items()} if isinstance(v, dict) else v[rows]) for k, v in s.items()}


def stack_rows(parts, order):
    """Assemble per-row score dicts computed on disjoint row sets back into the original row order."""
    first = parts[0][1]
    out = {}
    for k, v in first.items():
        if isinstance(v, dict):
            out[k] = {lv: np.empty((len(order),) + a.shape[1:], a.dtype) for lv, a in v.items()}
            for rows, s in parts:
                for lv in v:
                    out[k][lv][rows] = s[k][lv]
        else:
            out[k] = np.empty((len(order),) + v.shape[1:], v.dtype)
            for rows, s in parts:
                out[k][rows] = s[k]
    return out


def _summary(y, mu, s, cols, levels=COVERAGE_LEVELS):
    yy, mm = y[:, cols], mu[:, cols]
    e = mm - yy
    sd = s["sd"][:, cols]
    row = {
        "n": int(e.size),
        "mae_e4": E4 * float(np.abs(e).mean()),
        "rmse_e4": E4 * float(np.sqrt((e ** 2).mean())),
        "bias_e4": E4 * float(e.mean()),
        "rms_sd_e4": E4 * float(np.sqrt((sd ** 2).mean())),
        "rms_error_over_sd": float(np.sqrt(((e / sd) ** 2).mean())),
        "nlpd": float(s["nlpd"][:, cols].mean()),
        "nlpd_median": float(np.median(s["nlpd"][:, cols])),
        "crps_e4": E4 * float(s["crps"][:, cols].mean()),
    }
    errors = []
    for lv in levels:
        cov = float(s["inside"][lv][:, cols].mean())
        row[f"coverage_{level_key(lv)}"] = cov
        row[f"width_{level_key(lv)}_e4"] = E4 * float(2.0 * s["half"][lv][:, cols].mean())
        errors.append(abs(cov - lv))
    row["mace"] = float(np.mean(errors))
    return row


def pooled_table(y, mu, masks, scores):
    rows = []
    for scope in SCOPES:
        cols = masks[scope]
        for name, s in scores.items():
            rows.append({"scope": scope, "model": name, **_summary(y, mu, s, cols)})
    return pd.DataFrame(rows)


def identical_accuracy(table):
    """Means are shared: MAE, RMSE and bias must be equal across models within each scope."""
    for scope, f in table.groupby("scope"):
        for col in ("mae_e4", "rmse_e4", "bias_e4"):
            if f[col].nunique() != 1:
                raise RuntimeError(f"{scope}: {col} differs between models: {f[col].tolist()}")
    return True


# ---------------------------------------------------------------------------
# Day-block bootstrap
# ---------------------------------------------------------------------------


def _day_sums(s, days, cols, levels=COVERAGE_LEVELS):
    unique = np.unique(days)
    index = np.searchsorted(unique, days)
    n_days = len(unique)

    def per_day(values):
        return np.bincount(index, weights=values[:, cols].sum(axis=1), minlength=n_days)

    count = np.bincount(index, minlength=n_days) * int(cols.sum())
    inside = np.stack([per_day(s["inside"][lv].astype(float)) for lv in levels], axis=1)
    return {"nlpd": per_day(s["nlpd"]), "crps": per_day(s["crps"]), "count": count.astype(float), "inside": inside}


def _metrics_from_sums(sums, weights, levels=COVERAGE_LEVELS):
    count = weights @ sums["count"]
    cov = (weights @ sums["inside"]) / count[:, None]
    return {"nlpd": (weights @ sums["nlpd"]) / count, "crps": E4 * (weights @ sums["crps"]) / count,
            "mace": np.abs(cov - np.asarray(levels)[None, :]).mean(axis=1)}


def bootstrap_differences(scores, days, masks, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Paired day-block bootstrap of metric differences; row 0 of the weights is the observed sample."""
    n_days = len(np.unique(days))
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n_days), rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_rep)])
    rows = []
    for scope in SCOPES:
        values = {name: _metrics_from_sums(_day_sums(s, days, masks[scope]), weights) for name, s in scores.items()}
        for left, right in COMPARISONS:
            for metric in ("nlpd", "crps", "mace"):
                diff = values[left][metric] - values[right][metric]
                boot = diff[1:]
                rows.append({"scope": scope, "comparison": f"{left} - {right}", "metric": metric,
                             "difference": float(diff[0]), "ci_low": float(np.percentile(boot, 2.5)),
                             "ci_high": float(np.percentile(boot, 97.5)), "p_boot_below_0": float((boot < 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per bus and per day
# ---------------------------------------------------------------------------


def bus_table(y, mu, bus_order, measured_buses, scores):
    rows = []
    for j, bus in enumerate(bus_order):
        cols = np.zeros(len(bus_order), bool)
        cols[j] = True
        for name, s in scores.items():
            row = _summary(y, mu, s, cols)
            rows.append({"bus": int(bus), "measured": bool(bus in set(measured_buses)), "model": name, **row})
    return pd.DataFrame(rows)


def daily_table(y, mu, days, scores):
    rows = []
    cols = np.ones(y.shape[1], bool)
    for day in np.unique(days):
        r = days == day
        for name, s in scores.items():
            rows.append({"day_of_year": int(day), "model": name, **_summary(y[r], mu[r], subset_rows(s, r), cols)})
    return pd.DataFrame(rows)


def wins(table, unit, masks_by_unit=None):
    """Number of units (buses or days) on which T is better than G and than G_c (lower = better)."""
    rows = []
    pivot = {m: table.pivot(index=unit, columns="model", values=m) for m in ("nlpd", "crps_e4", "mace")}
    subsets = {"all": None} if masks_by_unit is None else masks_by_unit
    for subset, keep in subsets.items():
        for other in ("G", "G_c"):
            row = {"subset": subset, "comparison": f"T vs {other}"}
            for metric, p in pivot.items():
                p = p if keep is None else p.loc[keep]
                row[f"T_better_{metric}"] = int((p["T"] < p[other]).sum())
                row["n_units"] = int(len(p))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Distribution of standardized residuals, tails, PIT, reliability
# ---------------------------------------------------------------------------


def tail_table(models, z, masks):
    rows = []
    for scope in SCOPES:
        zz = z[:, masks[scope]].ravel()
        for q in EXCEEDANCE_THRESHOLDS:
            observed = float((np.abs(zz) > q).mean())
            row = {"scope": scope, "threshold": q, "observed": observed, "n_exceed": int((np.abs(zz) > q).sum())}
            for name, model in models.items():
                predicted = model.exceedance(q)
                row[f"predicted_{name}"] = predicted
                row[f"observed_over_predicted_{name}"] = observed / predicted if predicted > 0 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def moments_table(z, masks):
    rows = []
    for scope in SCOPES:
        zz = z[:, masks[scope]]
        rows.append({"scope": scope, "mean_z": float(zz.mean()), "sd_z": float(zz.std()),
                     "rms_z": float(np.sqrt((zz ** 2).mean())), "skewness": float(stats.skew(zz.ravel())),
                     "excess_kurtosis": float(stats.kurtosis(zz.ravel())),
                     "bus_median_excess_kurtosis": float(np.median(stats.kurtosis(zz, axis=0))),
                     "max_abs_z": float(np.abs(zz).max())})
    return pd.DataFrame(rows)


def pit_table(models, y, mu, sigma, masks, bins=PIT_BINS):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for scope in SCOPES:
        cols = masks[scope]
        for name, model in models.items():
            pit = model.pit(y[:, cols], mu[:, cols], sigma[:, cols]).ravel()
            freq = np.histogram(pit, bins=edges)[0] / pit.size
            rows.append({"scope": scope, "model": name, "mean_abs_dev_from_uniform": float(np.abs(freq - 1 / bins).mean()),
                         "lowest_bin": float(freq[0]), "highest_bin": float(freq[-1]),
                         **{f"bin_{i:02d}": float(f) for i, f in enumerate(freq)}})
    return pd.DataFrame(rows)


def reliability_table(models, y, mu, sigma, masks, levels=RELIABILITY_LEVELS):
    rows = []
    for scope in SCOPES:
        cols = masks[scope]
        err = np.abs(y[:, cols] - mu[:, cols])
        for name, model in models.items():
            for lv in levels:
                cov = float((err <= model.half_width(lv, sigma[:, cols])).mean())
                rows.append({"scope": scope, "model": name, "nominal": lv, "observed": cov, "error": cov - lv})
    return pd.DataFrame(rows)


def ranking_check(models, y, mu, sigma):
    """Shared parameters: every model's SD is a constant times sigma, so the rank order cannot change."""
    err = np.abs(y - mu)
    rho = np.array([stats.spearmanr(sigma[:, j], err[:, j]).statistic for j in range(y.shape[1])])
    factors = {name: float(m.sd_factor) for name, m in models.items()}
    for name, m in models.items():
        sd = m.sd(sigma)
        if not np.allclose(sd / sigma, factors[name], rtol=1e-12, atol=0):
            raise RuntimeError(f"{name}: SD is not a constant multiple of sigma.")
    return {"sd_factor": factors, "spearman_sd_abs_error_bus_median": float(np.median(rho)),
            "spearman_sd_abs_error_bus_min": float(rho.min()), "spearman_sd_abs_error_bus_max": float(rho.max()),
            "identical_for_all_models": True}
