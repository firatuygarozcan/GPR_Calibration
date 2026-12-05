"""Test-day evaluation of the homoscedastic and heteroscedastic configurations (|V| only).

All configurations share the GP mean and latent variance; they differ only in
the residual variance ``w`` (``(T, B)`` arrays, physical units).

Ground-truth operating conditions are used here for *retrospective* grouping
only; they never enter a variance model.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import simbench as sb
from scipy import stats

from ..scoring import gaussian_crps, gaussian_nlpd, marginal_metrics

RELIABILITY_LEVELS = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))
BOOTSTRAP_REPLICATES = 2000


# ---------------------------------------------------------------------------
# Scopes and operating conditions
# ---------------------------------------------------------------------------


def bus_scopes(layout, zi_buses):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    zi = set(int(b) for b in zi_buses)
    pos = {b: i for i, b in enumerate(targets)}
    sel = lambda cond: np.asarray([pos[b] for b in targets if cond(b)], dtype=int)  # noqa: E731
    return {
        "all_predicted_buses": np.arange(len(targets)),
        "measured": sel(lambda b: b in measured),
        "unmeasured": sel(lambda b: b not in measured),
        "zero_injection": sel(lambda b: b in zi),
        "zero_injection_measured": sel(lambda b: b in zi and b in measured),
        "zero_injection_unmeasured": sel(lambda b: b in zi and b not in measured),
    }


def ground_truth_conditions(net, payload, steps, target_buses):
    """Per-timestep retrospective operating conditions from the clean power flow and SimBench profiles."""
    absolute = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    steps = np.asarray(steps, int)
    load_p = absolute[("load", "p_mw")].loc[steps].sum(axis=1).to_numpy()
    pv_p = absolute[("sgen", "p_mw")].loc[steps].sum(axis=1).to_numpy()
    storage_p = absolute[("storage", "p_mw")].loc[steps].sum(axis=1).to_numpy()
    p = payload["states"]["p_mw"].loc[steps, [int(b) for b in target_buses]].to_numpy()
    vm = payload["states"]["vm_pu"].loc[steps, [int(b) for b in target_buses]].to_numpy()
    net_lv = p.sum(axis=1)  # consumption positive; < 0: the LV grid exports through the transformer
    return pd.DataFrame({
        "simbench_step": steps,
        "true_total_load_mw": load_p,
        "true_pv_generation_mw": pv_p,
        "true_storage_power_mw": storage_p,
        "true_net_lv_demand_mw": net_lv,
        "reverse_power_flow": net_lv < 0,
        "true_min_vm_pu": vm.min(axis=1),
        "true_max_vm_pu": vm.max(axis=1),
        "true_mean_vm_pu": vm.mean(axis=1),
    })


def condition_bins(conditions, features, step_in_day):
    """Categorical bins (test-set tertiles for continuous quantities)."""
    def tertiles(x, names=("low", "medium", "high")):
        q = np.quantile(x, [1 / 3, 2 / 3])
        return np.where(x <= q[0], names[0], np.where(x <= q[1], names[1], names[2]))

    pv = conditions["true_pv_generation_mw"].to_numpy()
    positive = pv[pv > 1e-9]
    median_pv = float(np.median(positive)) if positive.size else 0.0
    pv_bin = np.where(pv <= 1e-9, "zero", np.where(pv <= median_pv, "low", "high"))
    hours = np.asarray(step_in_day) // 4
    tod = np.select([hours < 6, hours < 12, hours < 18], ["00-06", "06-12", "12-18"], "18-24")
    return pd.DataFrame({
        "load_level": tertiles(conditions["true_total_load_mw"].to_numpy()),
        "pv_level": pv_bin,
        "reverse_power_flow": np.where(conditions["reverse_power_flow"].to_numpy(), "yes", "no"),
        "voltage_level_min_vm": tertiles(conditions["true_min_vm_pu"].to_numpy()),
        "measured_v_mean_feature": tertiles(np.asarray(features["v_mean"], float)),
        "time_of_day": tod,
    })


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _extra(y, mu, sd):
    z = (y - mu) / sd
    out = {"mean_variance": float(np.mean(sd ** 2)), "z_kurtosis_excess": float(stats.kurtosis(z.ravel())),
           "z_abs_gt_3_fraction": float(np.mean(np.abs(z) > 3))}
    for level in (0.5, 0.9, 0.95):
        k = 1.96 if level == 0.95 else float(stats.norm.ppf(0.5 + level / 2))
        out[f"coverage_{int(level * 100)}_lower_miss"] = float(np.mean(y < mu - k * sd))
        out[f"coverage_{int(level * 100)}_upper_miss"] = float(np.mean(y > mu + k * sd))
    return out


def metrics(y, mu, sd):
    return {**marginal_metrics(y, mu, sd), **_extra(y, mu, sd)}


def pooled_tables(y, configs, days, scopes):
    """``configs``: ``{name: (mu, v_lat, w)}`` arrays ``(T, B)`` (``w`` may be ``(B,)``)."""
    pooled, daily = [], []
    unique_days = np.unique(days)
    for config, (mu, v_lat, w) in configs.items():
        sd = np.sqrt(v_lat + w)
        for scope, cols in scopes.items():
            pooled.append({"configuration": config, "scope": scope, "n_buses": int(len(cols)),
                           **metrics(y[:, cols], mu[:, cols], sd[:, cols])})
            for day in unique_days:
                r = days == day
                daily.append({"configuration": config, "scope": scope, "day_of_year": int(day),
                              **marginal_metrics(y[r][:, cols], mu[r][:, cols], sd[r][:, cols])})
    return pd.DataFrame(pooled), pd.DataFrame(daily)


def bus_table(y, configs, layout, zi_buses):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    rows = []
    for config, (mu, v_lat, w) in configs.items():
        sd = np.sqrt(v_lat + w)
        for j, bus in enumerate(targets):
            rows.append({"configuration": config, "bus": int(bus), "simbench_name": layout["bus_names"][bus],
                         "measured_flag": bus in measured, "zero_injection_flag": bus in set(zi_buses),
                         **metrics(y[:, j], mu[:, j], sd[:, j])})
    return pd.DataFrame(rows)


def paired_day_tests(daily, pairs, scores=("nlpd", "crps", "mean_interval_width_95", "coverage_95", "z_rms"),
                     seed=20261205):
    """Day-level paired comparisons (day = independent unit; consecutive days remain weakly dependent)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (a, b) in pairs:
        for scope in daily["scope"].unique():
            da = daily[(daily["configuration"] == a) & (daily["scope"] == scope)].set_index("day_of_year")
            db = daily[(daily["configuration"] == b) & (daily["scope"] == scope)].set_index("day_of_year")
            for score in scores:
                diff = (da[score] - db[score]).to_numpy()
                n = len(diff)
                se = float(diff.std(ddof=1) / math.sqrt(n))
                boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOTSTRAP_REPLICATES)])
                try:
                    wil = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                except ValueError:
                    wil = float("nan")
                rows.append({"configuration_a": a, "configuration_b": b, "scope": scope, "score": score,
                             "mean_day_difference_a_minus_b": float(diff.mean()), "se": se,
                             "t_statistic": float(diff.mean() / se) if se > 0 else float("nan"),
                             "t_test_p": float(stats.ttest_1samp(diff, 0.0).pvalue) if se > 0 else float("nan"),
                             "wilcoxon_p": wil, "bootstrap_ci_low": float(np.quantile(boot, 0.025)),
                             "bootstrap_ci_high": float(np.quantile(boot, 0.975)),
                             "n_days": n, "days_a_lower": int((diff < 0).sum()), "days_a_higher": int((diff > 0).sum())})
    return pd.DataFrame(rows)


def conditional_table(y, configs, bins, scopes, days, scope_names=("all_predicted_buses", "unmeasured")):
    rows = []
    for config, (mu, v_lat, w) in configs.items():
        sd = np.sqrt(v_lat + w)
        for variable in bins.columns:
            for value in sorted(bins[variable].unique()):
                r = (bins[variable] == value).to_numpy()
                for scope in scope_names:
                    cols = scopes[scope]
                    m = marginal_metrics(y[r][:, cols], mu[r][:, cols], sd[r][:, cols])
                    rows.append({"configuration": config, "condition": variable, "bin": value, "scope": scope,
                                 "n_timesteps": int(r.sum()), "n_days": int(len(np.unique(days[r]))), **m})
    return pd.DataFrame(rows)


def reliability_table(y, configs, scopes, levels=RELIABILITY_LEVELS):
    rows = []
    for config, (mu, v_lat, w) in configs.items():
        z = np.abs(y - mu) / np.sqrt(v_lat + w)
        for scope, cols in scopes.items():
            zs = z[:, cols]
            for level in levels:
                k = float(stats.norm.ppf(0.5 + level / 2))
                rows.append({"configuration": config, "scope": scope, "nominal": float(level),
                             "observed": float(np.mean(zs <= k))})
    return pd.DataFrame(rows)


def pit_histogram(y, configs, scopes, n_bins=20):
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for config, (mu, v_lat, w) in configs.items():
        pit = stats.norm.cdf((y - mu) / np.sqrt(v_lat + w))
        for scope, cols in scopes.items():
            counts, _ = np.histogram(pit[:, cols].ravel(), bins=edges)
            for k in range(n_bins):
                rows.append({"configuration": config, "scope": scope, "bin_low": edges[k], "bin_high": edges[k + 1],
                             "density": float(counts[k] / counts.sum() * n_bins)})
    return pd.DataFrame(rows)


def error_vs_uncertainty(y, configs, days, scopes, n_bins=10):
    """Binned RMSE vs root-mean predicted variance (Levi et al. 2022) and rank correlations.

    * ``binned``: per configuration and scope, the (T x B) predictions are sorted
      by predicted sd and cut into ``n_bins`` equal-count bins; ENCE is the
      mean |RMV - RMSE| / RMV over bins.
    * ``correlations``: Spearman correlation between |e| and sd pooled within
      each bus (median over buses), within days (median over day x bus), and
      between daily RMS error and daily RMS sd across days (per bus, median).
    """
    binned, corr = [], []
    for config, (mu, v_lat, w) in configs.items():
        e = y - mu
        sd = np.sqrt(v_lat + w)
        for scope, cols in scopes.items():
            s, a = sd[:, cols].ravel(), np.abs(e[:, cols]).ravel()
            order = np.argsort(s, kind="stable")
            ence = []
            for k, chunk in enumerate(np.array_split(order, n_bins)):
                rmv, rmse = float(np.sqrt(np.mean(s[chunk] ** 2))), float(np.sqrt(np.mean(a[chunk] ** 2)))
                ence.append(abs(rmv - rmse) / rmv)
                binned.append({"configuration": config, "scope": scope, "bin": k, "rmv": rmv, "rmse": rmse,
                               "n": int(len(chunk))})
            within_bus, within_day, across_days = [], [], []
            unique_days = np.unique(days)
            for j in cols:
                if np.ptp(sd[:, j]) > 0:
                    within_bus.append(stats.spearmanr(np.abs(e[:, j]), sd[:, j]).statistic)
                d_rmse = np.array([np.sqrt(np.mean(e[days == d, j] ** 2)) for d in unique_days])
                d_rmv = np.array([np.sqrt(np.mean(sd[days == d, j] ** 2)) for d in unique_days])
                if np.ptp(d_rmv) > 0:
                    across_days.append(stats.spearmanr(d_rmse, d_rmv).statistic)
                for d in unique_days:
                    r = days == d
                    if np.ptp(sd[r, j]) > 0:
                        within_day.append(stats.spearmanr(np.abs(e[r, j]), sd[r, j]).statistic)
            corr.append({"configuration": config, "scope": scope, "ence": float(np.mean(ence)),
                         "spearman_abs_error_sd_within_bus_median": float(np.nanmedian(within_bus)) if within_bus else float("nan"),
                         "spearman_abs_error_sd_within_day_median": float(np.nanmedian(within_day)) if within_day else float("nan"),
                         "spearman_daily_rmse_rmv_across_days_median": float(np.nanmedian(across_days)) if across_days else float("nan"),
                         "sd_coefficient_of_variation_within_bus_mean": float(np.mean(sd[:, cols].std(axis=0) / sd[:, cols].mean(axis=0)))})
    return pd.DataFrame(binned), pd.DataFrame(corr)


def residual_variance_table(w0, w_by_dataset, v_lat_by_dataset, layout, zi_buses, config):
    """Per bus: original w0 vs the new input-dependent w on each dataset."""
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    rows = []
    for dataset, w in w_by_dataset.items():
        v_lat = v_lat_by_dataset[dataset]
        ratio = w / w0[None, :]
        for j, bus in enumerate(targets):
            q = np.quantile(w[:, j], [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
            rq = np.quantile(ratio[:, j], [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
            rows.append({
                "configuration": config, "dataset": dataset, "bus": int(bus),
                "simbench_name": layout["bus_names"][bus], "measured_flag": bus in measured,
                "zero_injection_flag": bus in set(zi_buses),
                "w_original": float(w0[j]), "w_original_std_pu": float(math.sqrt(w0[j])),
                "w_new_min": q[0], "w_new_q05": q[1], "w_new_q25": q[2], "w_new_median": q[3], "w_new_mean": float(w[:, j].mean()),
                "w_new_q75": q[4], "w_new_q95": q[5], "w_new_max": q[6],
                "ratio_min": rq[0], "ratio_q05": rq[1], "ratio_q25": rq[2], "ratio_median": rq[3],
                "ratio_mean": float(ratio[:, j].mean()), "ratio_q75": rq[4], "ratio_q95": rq[5], "ratio_max": rq[6],
                "v_latent_mean": float(v_lat[:, j].mean()),
                "latent_share_original_mean": float(np.mean(v_lat[:, j] / (v_lat[:, j] + w0[j]))),
                "latent_share_new_mean": float(np.mean(v_lat[:, j] / (v_lat[:, j] + w[:, j]))),
                "residual_share_new_mean": float(np.mean(w[:, j] / (v_lat[:, j] + w[:, j]))),
            })
    return pd.DataFrame(rows)


def conditional_bias_test(e, features, days, names):
    """Post-hoc: in-sample share of test squared error explained by a linear conditional mean (diagnostic)."""
    Z = np.column_stack([np.asarray(features[n], float) for n in names])
    A = np.column_stack([np.ones(len(Z)), (Z - Z.mean(0)) / Z.std(0)])
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    return float(1 - np.mean((e - A @ coef) ** 2) / np.mean(e ** 2))


def error_structure(e, days):
    """Decomposition of the squared error: per-bus daily mean, cross-bus common component."""
    frame = pd.DataFrame(e)
    frame["day"] = days
    daily_mean = frame.groupby("day").transform("mean").to_numpy()
    common = e.mean(axis=1, keepdims=True)
    return {"mse": float(np.mean(e ** 2)),
            "share_daily_mean_error_per_bus": float(np.mean(daily_mean ** 2) / np.mean(e ** 2)),
            "share_cross_bus_common_component": float(np.mean(common ** 2) / np.mean(e ** 2)),
            "mean_error": float(np.mean(e))}


def representativeness(features_cal, features_test, days_cal, days_test):
    rows = []
    for name in features_cal.columns:
        c, t = features_cal[name].to_numpy(float), features_test[name].to_numpy(float)
        out = (t < c.min()) | (t > c.max())
        daily_out = pd.Series(out).groupby(days_test).mean()
        rows.append({"feature": name, "calibration_min": float(c.min()), "calibration_max": float(c.max()),
                     "calibration_q05": float(np.quantile(c, 0.05)), "calibration_q95": float(np.quantile(c, 0.95)),
                     "test_min": float(t.min()), "test_max": float(t.max()),
                     "test_q05": float(np.quantile(t, 0.05)), "test_q95": float(np.quantile(t, 0.95)),
                     "test_fraction_outside_calibration_range": float(out.mean()),
                     "test_days_with_any_step_outside": int((daily_out > 0).sum()),
                     "test_fraction_below_calibration_min": float(np.mean(t < c.min())),
                     "test_fraction_above_calibration_max": float(np.mean(t > c.max()))})
    return pd.DataFrame(rows)
