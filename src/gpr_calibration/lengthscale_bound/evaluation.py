"""Evaluation of B and L18 on one day set (calibration or test).

Reuses the unchanged two-stage evaluation functions (pooled, reliability, per bus, per day, calibration summary,
day-block bootstrap of NLPD/CRPS/|log RMS z|/|coverage95 error|, temporal variability, calibration curves and
matched predictions). Adds the quantities of PROTOCOL.md that the two-stage module does not compute: MACE, the
latent/residual variance decomposition, the bootstrap of the relative RMSE and MAE change, MACE and the bus-median
Spearman(sigma, |e|), per-bus win counts, and log r / log s of the matched pairs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..scoring import interval_multiplier
from ..two_stage import evaluation as ev
from ..two_stage.config import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, COVERAGE_LEVELS
from .config import COMPARISON, MODEL_B, MODEL_L


def level_key(level):
    return f"{int(round(level * 100))}"


def add_mace(frame, levels=COVERAGE_LEVELS):
    frame = frame.copy()
    frame["mace"] = np.mean([np.abs(frame[f"coverage_{level_key(lv)}"] - lv) for lv in levels], axis=0)
    return frame


# ---------------------------------------------------------------------------
# Latent versus residual (White Noise) variance
# ---------------------------------------------------------------------------


def variance_tables(parts, layout):
    """``parts = {model: (v_lat (T, 43), w (43,))}`` in p.u.^2; sigma^2 = v_lat + w."""
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    pooled, per_bus = [], []
    for model, (v_lat, w) in parts.items():
        v = v_lat + w[None, :]
        share_t = v_lat / v
        for scope, cols in ev.scope_columns(layout).items():
            pooled.append({"model": model, "scope": scope,
                           "mean_latent_variance": float(v_lat[:, cols].mean()),
                           "mean_noise_variance": float(np.mean(np.broadcast_to(w[cols], v_lat[:, cols].shape))),
                           "mean_predictive_variance": float(v[:, cols].mean()),
                           "rms_latent_sd": float(np.sqrt(v_lat[:, cols].mean())),
                           "rms_noise_sd": float(np.sqrt(w[cols].mean())),
                           "rms_predictive_sd": float(np.sqrt(v[:, cols].mean())),
                           "latent_share_of_mean_variance": float(v_lat[:, cols].mean() / v[:, cols].mean()),
                           "median_latent_share": float(np.median(share_t[:, cols])),
                           "p95_latent_share": float(np.percentile(share_t[:, cols], 95))})
        for j, bus in enumerate(targets):
            per_bus.append({"model": model, "bus": int(bus), "measured_flag": int(bus) in measured,
                            "mean_latent_variance": float(v_lat[:, j].mean()), "noise_variance": float(w[j]),
                            "latent_share_of_mean_variance": float(v_lat[:, j].mean() / v[:, j].mean()),
                            "median_latent_share": float(np.median(share_t[:, j])),
                            "latent_sd_cv": float(np.sqrt(v_lat[:, j]).std() / np.sqrt(v_lat[:, j]).mean()),
                            "latent_sd_p95_over_p5": float(np.percentile(np.sqrt(v_lat[:, j]), 95)
                                                           / np.percentile(np.sqrt(v_lat[:, j]), 5))})
    return pd.DataFrame(pooled), pd.DataFrame(per_bus)


# ---------------------------------------------------------------------------
# Additional day-block bootstrap (same resamples as two_stage.evaluation.bootstrap_differences)
# ---------------------------------------------------------------------------


def bootstrap_weights(n_days, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_rep).astype(float)
    return np.vstack([np.ones(n_days), weights])  # row 0 = observed sample


def _rank_columns(a):
    return stats.rankdata(a, axis=0)


def _columnwise_pearson(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    return (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))


def spearman_by_bus(sd, abs_e):
    return _columnwise_pearson(_rank_columns(sd), _rank_columns(abs_e))


def bootstrap_extra(preds, y, days, layout, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, pairs=COMPARISON,
                    levels=COVERAGE_LEVELS):
    unique = np.unique(days)
    weights = bootstrap_weights(len(unique), n_rep, seed)
    rows_by_day = [np.flatnonzero(days == d) for d in unique]
    scopes = ev.scope_columns(layout)
    # Additive day sums: squared error, absolute error, count, inside at each level.
    sums = {}
    for model, (mu, sd) in preds.items():
        e = y - mu
        # same inclusion rule as scoring.marginal_sums: bounds count as inside
        inside = [(y >= mu - interval_multiplier(lv) * sd) & (y <= mu + interval_multiplier(lv) * sd)
                  for lv in levels]
        per_scope = {}
        for scope, cols in scopes.items():
            per_scope[scope] = np.array([[(e[r][:, cols] ** 2).sum(), np.abs(e[r][:, cols]).sum(), r.size * len(cols),
                                          *[ins[r][:, cols].sum() for ins in inside]] for r in rows_by_day])
        sums[model] = per_scope
    # Bus-wise Spearman(sigma, |e|) for every replicate (rows repeated by their day's multiplicity).
    rho = {model: np.empty((len(weights), y.shape[1])) for model in preds}
    for k, w in enumerate(weights):
        idx = np.concatenate([np.tile(rows_by_day[i], int(c)) for i, c in enumerate(w) if c > 0])
        for model, (mu, sd) in preds.items():
            rho[model][k] = spearman_by_bus(sd[idx], np.abs(y[idx] - mu[idx]))
    out = []
    for scope, cols in scopes.items():
        agg = {model: weights @ sums[model][scope] for model in preds}
        metric = {}
        for model, a in agg.items():
            cov = a[:, 3:] / a[:, 2:3]
            metric[model] = {"rmse": np.sqrt(a[:, 0] / a[:, 2]), "mae": a[:, 1] / a[:, 2],
                             "mace": np.abs(cov - np.asarray(levels)[None, :]).mean(axis=1),
                             "bus_median_spearman_sigma_abs_error": np.median(rho[model][:, cols], axis=1)}
        for left, right in pairs:
            values = {
                "relative_rmse_change": metric[left]["rmse"] / metric[right]["rmse"] - 1.0,
                "relative_mae_change": metric[left]["mae"] / metric[right]["mae"] - 1.0,
                "mace": metric[left]["mace"] - metric[right]["mace"],
                "bus_median_spearman_sigma_abs_error": (metric[left]["bus_median_spearman_sigma_abs_error"]
                                                        - metric[right]["bus_median_spearman_sigma_abs_error"]),
            }
            for name, diff in values.items():
                boot = diff[1:]
                out.append({"scope": scope, "comparison": f"{left}-{right}", "metric": name,
                            "difference": float(diff[0]), "ci95_low": float(np.quantile(boot, 0.025)),
                            "ci95_high": float(np.quantile(boot, 0.975)),
                            "fraction_replicates_below_zero": float((boot < 0).mean()),
                            "n_replicates": int(n_rep), "seed": int(seed), "resampling_unit": "day"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Per-bus wins, matched-pair log ratio
# ---------------------------------------------------------------------------


def bus_wins(bus, temporal, layout, left=MODEL_L, right=MODEL_B):
    rows = []
    for scope, cols in ev.scope_columns(layout).items():
        buses = [int(layout["target_buses"][c]) for c in cols]
        a = bus[bus["model"] == left].set_index("bus").loc[buses]
        b = bus[bus["model"] == right].set_index("bus").loc[buses]
        ta = temporal[temporal["model"] == left].set_index("bus").loc[buses]
        tb = temporal[temporal["model"] == right].set_index("bus").loc[buses]
        rows.append({"scope": scope, "comparison": f"{left} vs {right}", "n_buses": len(buses),
                     "lower_rmse": int((a["rmse"] < b["rmse"]).sum()),
                     "lower_nlpd": int((a["nlpd"] < b["nlpd"]).sum()),
                     "lower_crps": int((a["crps"] < b["crps"]).sum()),
                     "rms_z_closer_to_1": int((np.abs(np.log(a["z_rms"])) < np.abs(np.log(b["z_rms"]))).sum()),
                     "coverage95_closer": int(((a["coverage_95"] - 0.95).abs() < (b["coverage_95"] - 0.95).abs()).sum()),
                     "higher_spearman_sigma_abs_error": int((ta["spearman_sigma_abs_error"]
                                                             > tb["spearman_sigma_abs_error"]).sum())})
    return pd.DataFrame(rows)


def add_log_ratio(frame):
    frame = frame.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["log_r_over_log_s"] = np.log(frame["realized_rmse_ratio"]) / np.log(frame["predicted_sigma_ratio"])
    return frame


# ---------------------------------------------------------------------------
# Everything for one day set
# ---------------------------------------------------------------------------


def evaluate_day_set(preds, parts, y, days, layout, delta, out_dir, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, frame):
        frame.to_csv(out_dir / f"{name}.csv", index=False)
        files[name] = frame
        return frame

    save("pooled_metrics", add_mace(ev.pooled_table(preds, y, layout)))
    pooled_var, bus_var = variance_tables(parts, layout)
    save("variance_decomposition", pooled_var)
    save("variance_decomposition_bus", bus_var)
    save("reliability", ev.reliability_table(preds, y, layout))
    bus = save("bus_metrics", add_mace(ev.bus_table(preds, y, layout)))
    daily = save("daily_metrics", add_mace(ev.daily_table(preds, y, days, layout)))
    save("calibration_summary", ev.calibration_summary(bus, daily, preds, y, days, layout))
    boot = ev.bootstrap_differences(preds, y, days, layout, pairs=COMPARISON)
    save("bootstrap_differences", pd.concat([boot, bootstrap_extra(preds, y, days, layout)], ignore_index=True))
    temporal = save("temporal_bus", ev.temporal_table(preds, y, layout))
    save("temporal_summary", ev.temporal_summary(temporal, layout))
    save("bus_wins", bus_wins(bus, temporal, layout))
    curves, curve_summary = ev.calibration_curves(preds, y, layout)
    save("calibration_curves", curves)
    save("calibration_curve_summary", curve_summary)
    log(f"  marginal, daily, temporal and bootstrap metrics written to {out_dir.name}/")
    matched_bus, matched_pooled = ev.matched_analysis(preds, y, days, layout, delta)
    save("matched_pairs_bus", add_log_ratio(matched_bus))
    save("matched_pairs_pooled", add_log_ratio(matched_pooled))
    log(f"  matched-prediction analysis written to {out_dir.name}/")
    return files
