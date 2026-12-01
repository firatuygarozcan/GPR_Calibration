"""Metric tables: bus-wise, daily and pooled marginal metrics, joint scores, line differences.

Scopes follow PhI-GPR: ``unmeasured_only`` (non-reference buses without a
P/Q/|V| sensor; primary) and ``all_predicted_buses`` (all 43 targets).
Quantities with different units are never pooled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ENERGY_SCORE_SAMPLES, VARIOGRAM_ORDER
from .covariance import make_valid_correlation, shrink
from .scoring import (
    add_sums,
    chi2_diagnostics,
    difference_moments,
    energy_score,
    finalize_marginal,
    gaussian_crps,
    gaussian_nlpd,
    joint_nlpd,
    mahalanobis_and_logdet,
    marginal_metrics,
    marginal_sums,
    variogram_score,
)

PRIMARY_SCOPE = "unmeasured_only"
ALL_SCOPE = "all_predicted_buses"
SCOPES = (PRIMARY_SCOPE, ALL_SCOPE)


def scope_positions(layout):
    targets = layout["target_buses"]
    unmeasured = set(layout["unmeasured_buses"])
    return {
        PRIMARY_SCOPE: np.asarray([i for i, b in enumerate(targets) if b in unmeasured], dtype=int),
        ALL_SCOPE: np.arange(len(targets), dtype=int),
    }


def marginal_tables(season, dataset, model, quantity, unit, y, mu, stds, days, layout, selected=None):
    """``stds``: ``{uncertainty_name: (T, 43) std}``. Returns pooled, bus, daily, daily-bus frames."""
    positions = scope_positions(layout)
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    names = layout["bus_names"]
    days = np.asarray(days)
    pooled, bus_rows, daily, daily_bus = [], [], [], []
    base = {"season": season, "dataset": dataset, "model": model, "quantity": quantity, "unit": unit}
    for uncertainty, sd in stds.items():
        tag = {**base, "uncertainty": uncertainty, "selected_calibration": uncertainty == selected}
        for scope, cols in positions.items():
            metrics = marginal_metrics(y[:, cols], mu[:, cols], sd[:, cols])
            pooled.append({**tag, "scope": scope, "n_buses": int(len(cols)), **metrics})
            for day in np.unique(days):
                rows = days == day
                metrics = marginal_metrics(y[rows][:, cols], mu[rows][:, cols], sd[rows][:, cols])
                daily.append({**tag, "scope": scope, "day_of_year": int(day), "n_buses": int(len(cols)), **metrics})
        for j, bus in enumerate(targets):
            bus_tag = {**tag, "bus": int(bus), "bus_name": names[int(bus)], "measured_flag": int(bus) in measured}
            bus_rows.append({**bus_tag, **marginal_metrics(y[:, j], mu[:, j], sd[:, j])})
            for day in np.unique(days):
                rows = days == day
                daily_bus.append({**bus_tag, "day_of_year": int(day), **marginal_metrics(y[rows, j], mu[rows, j], sd[rows, j])})
    return pd.DataFrame(pooled), pd.DataFrame(bus_rows), pd.DataFrame(daily), pd.DataFrame(daily_bus)


def joint_tables(season, dataset, quantity, unit, y, mu, variants, days, steps, layout, seed,
                 n_samples=ENERGY_SCORE_SAMPLES, p=VARIOGRAM_ORDER):
    """``variants``: ``{name: (std (T, 43), C (43, 43) or None)}``.

    The energy score of every variant uses the same random draws (same seed).
    Returns pooled rows, daily rows and a per-timestep frame.
    """
    positions = scope_positions(layout)
    days = np.asarray(days)
    pooled, daily, per_step = [], [], []
    for scope, cols in positions.items():
        d = len(cols)
        for name, (sd, C) in variants.items():
            C_sub = None if C is None else np.asarray(C)[np.ix_(cols, cols)]
            ys, ms, ss = y[:, cols], mu[:, cols], sd[:, cols]
            m2, _ = mahalanobis_and_logdet(ys, ms, ss, C_sub)
            nlpd = joint_nlpd(ys, ms, ss, C_sub)
            es = energy_score(ys, ms, ss, C_sub, n_samples=n_samples, rng=seed)
            vs = variogram_score(ys, ms, ss, C_sub, p=p)
            tag = {"season": season, "dataset": dataset, "quantity": quantity, "unit": unit,
                   "scope": scope, "uncertainty_model": name, "dimension": int(d)}
            pooled.append({**tag, "n_timesteps": int(len(ys)), "joint_nlpd": float(nlpd.mean()),
                           "energy_score": float(es.mean()), "variogram_score": float(vs.mean()),
                           **chi2_diagnostics(m2, d)})
            for day in np.unique(days):
                rows = days == day
                daily.append({**tag, "day_of_year": int(day), "n_timesteps": int(rows.sum()),
                              "joint_nlpd": float(nlpd[rows].mean()), "energy_score": float(es[rows].mean()),
                              "variogram_score": float(vs[rows].mean()), **chi2_diagnostics(m2[rows], d)})
            per_step.append(pd.DataFrame({**{k: v for k, v in tag.items()}, "simbench_step": steps,
                                          "day_of_year": days, "joint_nlpd": nlpd, "mahalanobis2": m2,
                                          "energy_score": es, "variogram_score": vs}))
    return pd.DataFrame(pooled), pd.DataFrame(daily), pd.concat(per_step, ignore_index=True)


def line_difference_tables(season, dataset, quantity, y, mu, variants, lines, layout):
    """Differences ``x_from - x_to`` along lines (Delta theta, Delta |V|) under each uncertainty model."""
    position = {b: i for i, b in enumerate(layout["target_buses"])}
    pairs = [(position[a], position[b]) for _, a, b, _ in lines]
    a_idx = np.asarray([p[0] for p in pairs])
    b_idx = np.asarray([p[1] for p in pairs])
    true = y[:, a_idx] - y[:, b_idx]
    rows, pooled = [], []
    for name, (sd, C) in variants.items():
        mean, std = difference_moments(mu, sd, C, pairs)
        pooled_sums = None
        for k, (line_index, a, b, line_name) in enumerate(lines):
            metrics = marginal_metrics(true[:, k], mean[:, k], std[:, k])
            rows.append({"season": season, "dataset": dataset, "quantity": f"delta_{quantity}",
                         "uncertainty_model": name, "line_index": line_index, "line_name": line_name,
                         "from_bus": a, "to_bus": b, "true_mean": float(true[:, k].mean()),
                         "true_std": float(true[:, k].std()), **metrics})
            pooled_sums = add_sums(pooled_sums, marginal_sums(true[:, k], mean[:, k], std[:, k]))
        pooled.append({"season": season, "dataset": dataset, "quantity": f"delta_{quantity}",
                       "uncertainty_model": name, "n_lines": len(lines), **finalize_marginal(pooled_sums)})
    return pd.DataFrame(pooled), pd.DataFrame(rows)


def shrinkage_sensitivity(season, dataset, quantity, y, mu, std, R, deltas, delta_used, lines, layout):
    """POST-HOC sensitivity of the joint scores to the shrinkage intensity (not used for any choice).

    ``R`` is the unshrunk calibration-day correlation; every other input is fixed.
    """
    position = {b: i for i, b in enumerate(layout["target_buses"])}
    pairs = [(position[a], position[b]) for _, a, b, _ in lines]
    a_idx = np.asarray([p[0] for p in pairs])
    b_idx = np.asarray([p[1] for p in pairs])
    true = y[:, a_idx] - y[:, b_idx]
    rows = []
    for delta in deltas:
        C, _ = make_valid_correlation(shrink(R, delta))
        base = {"season": season, "dataset": dataset, "quantity": quantity, "delta": float(delta),
                "is_delta_used": bool(np.isclose(delta, delta_used)), "post_hoc": True}
        for scope, cols in scope_positions(layout).items():
            sub = C[np.ix_(cols, cols)]
            nlpd = joint_nlpd(y[:, cols], mu[:, cols], std[:, cols], sub)
            m2, _ = mahalanobis_and_logdet(y[:, cols], mu[:, cols], std[:, cols], sub)
            rows.append({**base, "target": f"joint_{scope}", "joint_nlpd": float(nlpd.mean()),
                         "condition_number": float(np.linalg.cond(C)), **chi2_diagnostics(m2, len(cols))})
        mean, sd = difference_moments(mu, std, C, pairs)
        metrics = marginal_metrics(true, mean, sd)
        rows.append({**base, "target": "line_differences", "coverage_95": metrics["coverage_95"],
                     "z_rms": metrics["z_rms"], "crps": metrics["crps"], "nlpd": metrics["nlpd"],
                     "mean_interval_width_95": metrics["mean_interval_width_95"]})
    return pd.DataFrame(rows)


def long_metrics(pooled):
    """Original PhI-GPR long metric format (one row per metric)."""
    id_columns = ["season", "dataset", "model", "uncertainty", "selected_calibration", "scope", "quantity", "unit",
                  "n_predictions", "n_buses"]
    value_columns = [c for c in pooled.columns if c not in id_columns]
    frame = pooled.melt(id_vars=id_columns, value_vars=value_columns, var_name="metric", value_name="value")
    return frame[["season", "dataset", "model", "uncertainty", "selected_calibration", "scope", "quantity", "unit",
                  "metric", "value", "n_predictions", "n_buses"]]


__all__ = [
    "SCOPES", "PRIMARY_SCOPE", "ALL_SCOPE", "scope_positions", "marginal_tables", "joint_tables",
    "line_difference_tables", "long_metrics", "shrinkage_sensitivity", "gaussian_nlpd", "gaussian_crps",
]
