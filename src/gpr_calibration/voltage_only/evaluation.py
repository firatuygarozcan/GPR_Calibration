"""Evaluation of A-E on one day set (calibration or test), PROTOCOL.md section 7.

Reuses the unchanged two-stage evaluation functions (pooled, reliability, per bus, per day, calibration summary,
day-block bootstrap of NLPD/CRPS/|log RMS z|/|coverage95 error|, temporal variability, calibration curves and
matched predictions) and the helpers of the length-scale experiment (MACE, latent/residual variance, bootstrap of
relative RMSE/MAE, MACE and bus-median Spearman, log r / log s), generalized to five models and five comparisons.
Adds the pairwise uncertainty ranking accuracy (temporal within bus, cross-bus within time step, spatial), pooled
correlations, measured-versus-unmeasured ratios, per-bus uncertainty quantiles and calibration-curve slopes.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ..scoring import interval_multiplier
from ..two_stage import evaluation as ev
from ..two_stage.config import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, COVERAGE_LEVELS
from .config import COMPARISONS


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
            lat_sd = np.sqrt(np.maximum(v_lat[:, j], 0.0))
            per_bus.append({"model": model, "bus": int(bus), "measured_flag": int(bus) in measured,
                            "mean_latent_variance": float(v_lat[:, j].mean()), "noise_variance": float(w[j]),
                            "latent_share_of_mean_variance": float(v_lat[:, j].mean() / v[:, j].mean()),
                            "median_latent_share": float(np.median(share_t[:, j])),
                            "latent_sd_cv": float(lat_sd.std() / lat_sd.mean()),
                            "latent_sd_p95_over_p5": float(np.percentile(lat_sd, 95) / np.percentile(lat_sd, 5))})
    return pd.DataFrame(pooled), pd.DataFrame(per_bus)


# ---------------------------------------------------------------------------
# Additional day-block bootstrap (same resamples as two_stage.evaluation.bootstrap_differences)
# ---------------------------------------------------------------------------


def bootstrap_weights(n_days, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_rep).astype(float)
    return np.vstack([np.ones(n_days), weights])  # row 0 = observed sample


def _columnwise_pearson(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    return (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))


def spearman_by_bus(sd, abs_e):
    return _columnwise_pearson(stats.rankdata(sd, axis=0), stats.rankdata(abs_e, axis=0))


def bootstrap_extra(preds, y, days, layout, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, pairs=COMPARISONS,
                    levels=COVERAGE_LEVELS):
    unique = np.unique(days)
    weights = bootstrap_weights(len(unique), n_rep, seed)
    rows_by_day = [np.flatnonzero(days == d) for d in unique]
    scopes = ev.scope_columns(layout)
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
# Pairwise uncertainty ranking accuracy
# ---------------------------------------------------------------------------


def _tie_pairs(*arrays):
    _, counts = np.unique(np.column_stack(arrays), axis=0, return_counts=True)
    return float((counts * (counts - 1) / 2).sum())


def harrell_c(sd, abs_e):
    """Over all pairs with different |e|: fraction where the larger sigma goes with the larger |e|; sigma ties
    count 1/2. Exact, from Kendall's tau_b and the tie counts (O(n log n))."""
    sd = np.asarray(sd, float)
    abs_e = np.asarray(abs_e, float)
    n = sd.size
    n0 = n * (n - 1) / 2
    n1, n2, n3 = _tie_pairs(sd), _tie_pairs(abs_e), _tie_pairs(sd, abs_e)
    if n0 - n2 <= 0:
        return np.nan
    if n0 - n1 <= 0:  # sigma constant: every pair is a sigma tie
        return 0.5
    tau = stats.kendalltau(sd, abs_e, variant="b").statistic
    s = tau * math.sqrt((n0 - n1) * (n0 - n2))
    n_c = (s + n0 - n1 - n2 + n3) / 2
    return float((n_c + 0.5 * (n1 - n3)) / (n0 - n2))


def cross_bus_c(sd, abs_e):
    """Per time step: Harrell's C over the pairs of columns (buses); returns the per-time-step values."""
    i, j = np.triu_indices(sd.shape[1], k=1)
    ds = sd[:, i] - sd[:, j]
    de = abs_e[:, i] - abs_e[:, j]
    valid = de != 0
    score = np.where(ds == 0, 0.5, (np.sign(ds) == np.sign(de)).astype(float))
    with np.errstate(invalid="ignore"):
        return (score * valid).sum(axis=1) / valid.sum(axis=1)


def ranking_tables(preds, y, layout):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    per_bus, pooled = [], []
    for model, (mu, sd) in preds.items():
        abs_e = np.abs(y - mu)
        c_bus = np.array([harrell_c(sd[:, j], abs_e[:, j]) for j in range(len(targets))])
        tau_bus = np.array([stats.kendalltau(sd[:, j], abs_e[:, j], variant="b").statistic for j in range(len(targets))])
        rho_bus = spearman_by_bus(sd, abs_e)
        for j, bus in enumerate(targets):
            s = sd[:, j]
            per_bus.append({"model": model, "bus": int(bus), "measured_flag": int(bus) in measured,
                            "temporal_c": float(c_bus[j]), "kendall_tau_b": float(tau_bus[j]),
                            "spearman_sigma_abs_error": float(rho_bus[j]),
                            "rms_sigma": float(np.sqrt(np.mean(s * s))), "sigma_p05": float(np.percentile(s, 5)),
                            "sigma_p50": float(np.median(s)), "sigma_p95": float(np.percentile(s, 95)),
                            "rmse": float(np.sqrt(np.mean((y[:, j] - mu[:, j]) ** 2))),
                            "rms_sigma_over_rmse": float(np.sqrt(np.mean(s * s)) / np.sqrt(np.mean((y[:, j] - mu[:, j]) ** 2)))})
        for scope, cols in ev.scope_columns(layout).items():
            rms_sigma = np.sqrt(np.mean(sd[:, cols] ** 2, axis=0))
            rmse = np.sqrt(np.mean((y[:, cols] - mu[:, cols]) ** 2, axis=0))
            cb = cross_bus_c(sd[:, cols], abs_e[:, cols])
            pooled.append({
                "model": model, "scope": scope, "n_buses": int(len(cols)),
                "bus_median_temporal_c": float(np.median(c_bus[cols])),
                "bus_mean_temporal_c": float(np.mean(c_bus[cols])),
                "n_buses_temporal_c_above_half": int((c_bus[cols] > 0.5).sum()),
                "bus_median_kendall_tau_b": float(np.median(tau_bus[cols])),
                "bus_median_spearman_sigma_abs_error": float(np.median(rho_bus[cols])),
                "cross_bus_c_mean_over_time": float(np.nanmean(cb)),
                "cross_bus_c_median_over_time": float(np.nanmedian(cb)),
                "spatial_spearman_rms_sigma_vs_rmse": float(stats.spearmanr(rms_sigma, rmse).statistic),
                "pooled_spearman_sigma_abs_error": float(stats.spearmanr(sd[:, cols].ravel(),
                                                                         abs_e[:, cols].ravel()).statistic),
                "pooled_pearson_sigma_abs_error": float(np.corrcoef(sd[:, cols].ravel(), abs_e[:, cols].ravel())[0, 1]),
            })
    return pd.DataFrame(per_bus), pd.DataFrame(pooled)


def measured_unmeasured(preds, y, layout):
    """RMS sigma and RMSE of the unmeasured over the measured buses (spatial uncertainty sensitivity)."""
    scopes = ev.scope_columns(layout)
    rows = []
    for model, (mu, sd) in preds.items():
        r = {"model": model}
        for scope in ("unmeasured", "measured"):
            cols = scopes[scope]
            r[f"rms_sigma_{scope}"] = float(np.sqrt(np.mean(sd[:, cols] ** 2)))
            r[f"rmse_{scope}"] = float(np.sqrt(np.mean((y[:, cols] - mu[:, cols]) ** 2)))
        r["rms_sigma_ratio_unmeasured_over_measured"] = r["rms_sigma_unmeasured"] / r["rms_sigma_measured"]
        r["rmse_ratio_unmeasured_over_measured"] = r["rmse_unmeasured"] / r["rmse_measured"]
        r["log_sigma_ratio_over_log_rmse_ratio"] = (math.log(r["rms_sigma_ratio_unmeasured_over_measured"])
                                                    / math.log(r["rmse_ratio_unmeasured_over_measured"]))
        rows.append(r)
    return pd.DataFrame(rows)


def curve_slopes(curves):
    """OLS slope of log RMSE on log RMS sigma over the sigma bins (1 = sigma variation matches error variation)."""
    rows = []
    for (model, scope, curve), f in curves.groupby(["model", "scope", "curve"], sort=False):
        x, z = np.log(f["rms_sigma"].to_numpy()), np.log(f["rmse"].to_numpy())
        slope = float(np.polyfit(x, z, 1)[0]) if np.ptp(x) > 0 else np.nan
        rows.append({"model": model, "scope": scope, "curve": curve, "log_log_slope": slope,
                     "log_sigma_range": float(np.ptp(x)), "log_rmse_range": float(np.ptp(z))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-bus wins, matched-pair log ratio
# ---------------------------------------------------------------------------


def bus_wins(bus, temporal, ranking, layout, pairs=COMPARISONS):
    rows = []
    for left, right in pairs:
        for scope, cols in ev.scope_columns(layout).items():
            buses = [int(layout["target_buses"][c]) for c in cols]

            def pick(frame, model):
                return frame[frame["model"] == model].set_index("bus").loc[buses]

            a, b = pick(bus, left), pick(bus, right)
            ta, tb = pick(temporal, left), pick(temporal, right)
            ra, rb = pick(ranking, left), pick(ranking, right)
            rows.append({"scope": scope, "comparison": f"{left} vs {right}", "n_buses": len(buses),
                         "lower_rmse": int((a["rmse"] < b["rmse"]).sum()),
                         "lower_nlpd": int((a["nlpd"] < b["nlpd"]).sum()),
                         "lower_crps": int((a["crps"] < b["crps"]).sum()),
                         "rms_z_closer_to_1": int((np.abs(np.log(a["z_rms"])) < np.abs(np.log(b["z_rms"]))).sum()),
                         "coverage95_closer": int(((a["coverage_95"] - 0.95).abs() < (b["coverage_95"] - 0.95).abs()).sum()),
                         "higher_spearman_sigma_abs_error": int((ta["spearman_sigma_abs_error"]
                                                                 > tb["spearman_sigma_abs_error"]).sum()),
                         "higher_temporal_c": int((ra["temporal_c"] > rb["temporal_c"]).sum()),
                         "larger_rms_sigma": int((ra["rms_sigma"] > rb["rms_sigma"]).sum()),
                         "larger_sigma_cv": int((ta["sigma_cv"] > tb["sigma_cv"]).sum())})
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
    temporal = save("temporal_bus", ev.temporal_table(preds, y, layout))
    save("temporal_summary", ev.temporal_summary(temporal, layout))
    ranking_bus, ranking_pooled = ranking_tables(preds, y, layout)
    save("ranking_bus", ranking_bus)
    save("ranking_summary", ranking_pooled)
    save("measured_vs_unmeasured", measured_unmeasured(preds, y, layout))
    save("bus_wins", bus_wins(bus, temporal, ranking_bus, layout))
    curves, curve_summary = ev.calibration_curves(preds, y, layout)
    save("calibration_curves", curves)
    save("calibration_curve_summary", curve_summary.merge(curve_slopes(curves), on=["model", "scope", "curve"]))
    log(f"  marginal, daily, temporal and ranking metrics written to {out_dir.name}/")
    boot = ev.bootstrap_differences(preds, y, days, layout, pairs=COMPARISONS)
    save("bootstrap_differences", pd.concat([boot, bootstrap_extra(preds, y, days, layout)], ignore_index=True))
    log(f"  bootstrap written to {out_dir.name}/")
    matched_bus, matched_pooled = ev.matched_analysis(preds, y, days, layout, delta)
    save("matched_pairs_bus", add_log_ratio(matched_bus))
    save("matched_pairs_pooled", add_log_ratio(matched_pooled))
    log(f"  matched-prediction analysis written to {out_dir.name}/")
    return files
