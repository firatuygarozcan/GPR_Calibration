"""Final test evaluation of the frozen seasonal models (runs once, after the freeze).

Order of operations (nothing is fitted here):

1. ``freeze.verify_freeze`` -> ``isolation.unlock_test_data``; without a
   verified freeze record the function raises before any data are built.
2. Per season: rebuild the GP from its development data and check that it
   reproduces the frozen hyperparameters, the training-data hashes and the
   development predictions (``reproduce_gp``).
3. Per season: test power flow and datasets (role ``test``), GP predictions,
   frozen w_i(x) of every configuration (``frozen.residual_variance``) and the
   D2 rescaling (predicted variances only).
4. ``analyse``: every pre-registered table of protocol §5 for that season.
5. Across seasons: Holm adjustment of the four primary tests, pooled
   analyses, cross-season model table and the comparison with the original
   winter experiment (whose winter test days were inspected before).

``analyse`` takes plain arrays, so the analysis code can be exercised on
development data without touching test data (see the tests).
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
from scipy import stats

from ... import __version__
from ...config import RESULTS_ROOT
from ...dataset import VOLTAGE, target_column
from ...pipeline import fit_gp, quiet_warnings
from ...provenance import git_state, package_versions, write_json
from ...scoring import gaussian_crps, gaussian_nlpd, marginal_metrics
from .. import evaluation as ev
from .. import variance_model as vm
from ..gp_stage import predict_decomposed
from . import data, freeze, frozen, inference, isolation, paths, protocol
from .development import GP_TAG, array_hash

A, B, C, D1, D2 = ("A_homoscedastic", "B_heteroscedastic", "C_constant_refit", "D1_cv_best",
                   "D2_variance_matched_B")
CONFIG_NAMES = (A, B, C, D1, D2)
CONTRASTS = (protocol.PRIMARY_CONTRAST,) + tuple(protocol.SECONDARY_CONTRASTS)
DAILY_SCORES = ("nlpd", "crps", "coverage_50", "coverage_90", "coverage_95", "mean_interval_width_95", "z_rms",
                "mae", "rmse", "mean_std")
STRATUM_SCOPES = ("all_predicted_buses", "measured", "unmeasured")
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
ORIGINAL_WINTER = RESULTS_ROOT / "heteroscedastic" / "winter"


# ---------------------------------------------------------------------------
# GP reproduction and test arrays
# ---------------------------------------------------------------------------

def _close(a, b, rtol=1e-9, atol=0.0):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol))


def reproduce_gp(season, record, log=print):
    """GP of the season rebuilt from its development data; raises unless it matches the frozen record."""
    split = isolation.development_split(season)
    ctx = data.season_context(season, "development", {"train": split["training_days"],
                                                       "variance_model": split["variance_model_days"]}, log=log)
    targets = ctx["layout"]["target_buses"]
    if [int(b) for b in targets] != record["bus_order"]:
        raise RuntimeError(f"{season}: bus order differs from the frozen record.")
    columns = [target_column(VOLTAGE, b) for b in targets]
    X_train, Y_train = ctx["data"]["train"]["X_zi"], ctx["data"]["train"]["Y"][columns]
    gp = record["gp"]
    checks = {
        "training_inputs_sha256": array_hash(X_train.to_numpy(float)) == gp["training_inputs_sha256"],
        "training_targets_sha256": array_hash(Y_train.to_numpy(float)) == gp["training_targets_sha256"],
        "input_columns": list(X_train.columns) == gp["input_columns"],
    }
    model, _, _ = fit_gp(X_train, Y_train, VOLTAGE, paths.cache_directory(season, "development") / "checkpoints", GP_TAG)
    hyper = model.hyperparameters()
    checks["hyperparameters"] = all(_close(hyper[k], gp["hyperparameters"][k], rtol=1e-10) for k in
                                    ("constant_value", "length_scale", "noise_levels"))
    vmd = ctx["data"]["variance_model"]
    pred = predict_decomposed(model, vmd["X_zi"], vmd["meta"])
    checks["w0_physical"] = _close(pred["w"], gp["w0_physical"], rtol=1e-12)
    mean_hash = array_hash(pred["mean"]) == gp["variance_model_day_mean_sha256"]
    vlat_hash = array_hash(pred["v_lat"]) == gp["variance_model_day_v_lat_sha256"]
    checks["development_mean_sha256"] = mean_hash
    checks["development_v_lat_sha256"] = vlat_hash
    if not all(checks.values()):
        raise RuntimeError(f"{season}: the rebuilt GP does not reproduce the frozen record: {checks}")
    log(f"[{season}] GP reproduced: {model.kernel_string()}")
    return model, ctx, {"season": season, "checks": checks, "kernel": model.kernel_string()}


def test_arrays(season, model, record, log=print):
    days = isolation.test_days(season)
    ctx = data.season_context(season, "test", {"test": days}, log=log)
    targets = ctx["layout"]["target_buses"]
    columns = [target_column(VOLTAGE, b) for b in targets]
    test = ctx["data"]["test"]
    pred = predict_decomposed(model, test["X_zi"], test["meta"])
    if not _close(pred["w"], record["gp"]["w0_physical"], rtol=1e-12):
        raise RuntimeError(f"{season}: residual variance of the GP differs from the frozen w0.")
    meta = test["meta"]
    steps = meta["simbench_step"].astype(int).to_numpy()
    return {
        "y": test["Y"][columns].to_numpy(float), "mean": pred["mean"], "v_lat": pred["v_lat"], "w0": pred["w"],
        "features": vm.operating_features(test["X_zi"], test["input_roles"]).reset_index(drop=True),
        "meta": meta.reset_index(drop=True), "layout": ctx["layout"], "zi_buses": ctx["zi_buses"],
        "conditions": data.operating_conditions(ctx["payload"], steps, ctx["layout"]),
        "zi_check": {k: v for k, v in ctx["zi_check"].items() if not isinstance(v, pd.DataFrame)},
        "decomposition_max_relative_deviation": pred["decomposition_max_relative_deviation"],
    }


def configurations(arrays, record):
    """Residual variances of every configuration (T, B); D2 uses predicted variances only."""
    w0, v_lat, features = arrays["w0"], arrays["v_lat"], arrays["features"]
    T = v_lat.shape[0]
    w = {A: np.broadcast_to(w0[None, :], (T, w0.size)).copy()}
    log_m, clipped = {}, {}
    for name in (B, C, D1):
        w[name], log_m[name], clipped[name] = frozen.residual_variance(record["models"][name], w0, features, v_lat)
    kappa = float(w[A].mean() / w[B].mean())
    w[D2] = kappa * w[B]
    for name, value in w.items():
        if not (np.isfinite(value).all() and (value > 0).all()):
            raise RuntimeError(f"Invalid residual variance for {name}.")
    names = {name: record["models"][name]["feature_transform"]["names"]
             if record["models"][name]["feature_transform"] else [] for name in (B, C, D1)}
    return w, {"kappa_D2": kappa, "log_multiplier": log_m,
               "clipped_fraction": {k: dict(zip(names[k], np.asarray(v).tolist())) for k, v in clipped.items()}}


# ---------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------

def hours(meta):
    return np.array([int(str(t)[11:13]) for t in meta["timestamp"]])


def strata(conditions, thresholds, hour):
    def tertile(x, bounds):
        return np.where(x <= bounds[0], "low", np.where(x <= bounds[1], "medium", "high"))

    pv = conditions["true_pv_generation_mw"].to_numpy()
    high = thresholds["pv_high_threshold_mw"]
    pv_bin = np.where(pv <= thresholds["pv_zero_threshold_mw"], "zero",
                      np.where(pv <= (np.inf if high is None else high), "low", "high"))
    blocks = protocol.TIME_OF_DAY_BLOCKS_HOURS
    tod = np.empty(len(hour), dtype=object)
    for lo, hi in zip(blocks[:-1], blocks[1:]):
        tod[(hour >= lo) & (hour < hi)] = f"{lo:02d}-{hi:02d}"
    return pd.DataFrame({
        "load_level": tertile(conditions["true_total_load_mw"].to_numpy(), thresholds["load_tertile_bounds_mw"]),
        "min_voltage_level": tertile(conditions["true_min_vm_pu"].to_numpy(), thresholds["min_voltage_tertile_bounds_pu"]),
        "pv_level": pv_bin,
        "reverse_flow_trafo": np.where(conditions["reverse_flow_trafo"].to_numpy(), "yes", "no"),
        "reverse_flow_aggregated": np.where(conditions["reverse_flow_aggregated"].to_numpy(), "yes", "no"),
        "time_of_day": tod,
    })


# ---------------------------------------------------------------------------
# Analysis of one season (arrays only)
# ---------------------------------------------------------------------------

def _daily_contrasts(daily, contrasts, scopes, scores):
    rows = []
    for a, b in contrasts:
        for scope in scopes:
            da = daily[(daily["configuration"] == a) & (daily["scope"] == scope)].set_index("day_of_year").sort_index()
            db = daily[(daily["configuration"] == b) & (daily["scope"] == scope)].set_index("day_of_year").sort_index()
            for score in scores:
                d = (da[score] - db[score]).to_numpy()
                rows.append({"configuration_a": a, "configuration_b": b, "scope": scope, "score": score,
                             **inference.paired_test(d)})
    return pd.DataFrame(rows)


def analyse(season, arrays, w, extra, record, out, log=print, dataset_label="test"):
    """Every table of protocol §5 for one season; returns a summary dict."""
    out.mkdir(parents=True, exist_ok=True)
    y, mu, v_lat = arrays["y"], arrays["mean"], arrays["v_lat"]
    meta, layout = arrays["meta"], arrays["layout"]
    days = meta["day_of_year"].astype(int).to_numpy() if "day_of_year" in meta else meta["day"].astype(int).to_numpy()
    unique_days = np.unique(days)
    day_index = np.searchsorted(unique_days, days)
    T, nb = y.shape
    targets = layout["target_buses"]
    scopes_all = ev.bus_scopes(layout, arrays["zi_buses"])
    scopes = {k: scopes_all[k] for k in protocol.SCOPES}
    configs = {name: (mu, v_lat, w[name]) for name in CONFIG_NAMES}
    sd = {name: np.sqrt(v_lat + w[name]) for name in CONFIG_NAMES}
    e = y - mu
    nlpd = {name: gaussian_nlpd(y, mu, sd[name]) for name in CONFIG_NAMES}
    crps = {name: gaussian_crps(y, mu, sd[name]) for name in CONFIG_NAMES}

    # ---- identity checks (mean and latent variance shared, w replaced not added)
    checks = {
        "mean_identical_across_configurations": True,  # one array object is used for every configuration
        "A_residual_variance_equals_w0": bool(np.array_equal(w[A], np.broadcast_to(arrays["w0"][None, :], (T, nb)))),
        "D2_mean_variance_matches_A": bool(abs((v_lat + w[D2]).mean() / (v_lat + w[A]).mean() - 1) < 1e-10),
        "all_variances_positive": bool(all((v_lat + w[n] > 0).all() for n in CONFIG_NAMES)),
    }

    # ---- pooled and daily metrics
    pooled, daily = ev.pooled_tables(y, configs, days, scopes)
    pooled.insert(0, "season", season)
    daily.insert(0, "season", season)
    pooled.to_csv(out / "metrics_pooled.csv", index=False)
    daily.to_csv(out / "metrics_daily.csv", index=False)
    contrasts = _daily_contrasts(daily, CONTRASTS, protocol.SCOPES, DAILY_SCORES)
    contrasts.insert(0, "season", season)
    contrasts.to_csv(out / "contrasts_daily_inference.csv", index=False)
    primary = contrasts[(contrasts["configuration_a"] == protocol.PRIMARY_CONTRAST[0]) &
                        (contrasts["configuration_b"] == protocol.PRIMARY_CONTRAST[1]) &
                        (contrasts["scope"] == protocol.PRIMARY_SCOPE) &
                        (contrasts["score"] == protocol.PRIMARY_SCORE)].iloc[0].to_dict()

    # ---- bus-wise
    buses = ev.bus_table(y, configs, layout, arrays["zi_buses"])
    buses.insert(0, "season", season)
    buses.to_csv(out / "metrics_by_bus.csv", index=False)
    bus_rows = []
    for a, b in ((B, A), (C, A), (D2, A), (B, D2)):
        for score, values in (("nlpd", nlpd), ("crps", crps)):
            daily_by_bus = pd.DataFrame(values[a] - values[b]).groupby(days).mean().sort_index().to_numpy()
            for j, bus in enumerate(targets):
                res = inference.paired_test(daily_by_bus[:, j])
                bus_rows.append({"season": season, "configuration_a": a, "configuration_b": b, "score": score,
                                 "bus": int(bus), "measured_flag": bus in set(layout["measured_buses"]),
                                 **{k: res[k] for k in ("mean_difference", "hac_se", "p_value", "ci95_low",
                                                        "ci95_high", "days_negative", "days_positive")}})
    pd.DataFrame(bus_rows).to_csv(out / "contrasts_by_bus.csv", index=False)

    # ---- operating conditions and strata
    conditions = arrays["conditions"].reset_index(drop=True)
    hour = hours(meta)
    labels = strata(conditions, record["stratum_thresholds"], hour)
    step_table = pd.concat([meta[["simbench_step", "timestamp"]].reset_index(drop=True),
                            pd.DataFrame({"day_of_year": days, "hour": hour}), conditions.drop(columns="simbench_step"),
                            arrays["features"].add_prefix("feature_"), labels.add_prefix("stratum_")], axis=1)
    step_table.to_parquet(out / "operating_conditions.parquet", index=False)
    agreement = pd.crosstab(labels["reverse_flow_trafo"], labels["reverse_flow_aggregated"]).reset_index()
    agreement.to_csv(out / "reverse_flow_definition_agreement.csv", index=False)
    stratum_metrics, stratum_contrasts = [], []
    for variable in labels.columns:
        for value in sorted(labels[variable].unique()):
            r = (labels[variable] == value).to_numpy()
            for scope in STRATUM_SCOPES:
                cols = scopes[scope]
                for name in CONFIG_NAMES:
                    stratum_metrics.append({
                        "season": season, "condition": variable, "bin": value, "scope": scope, "configuration": name,
                        "n_timesteps": int(r.sum()), "n_days": int(len(np.unique(days[r]))),
                        **marginal_metrics(y[r][:, cols], mu[r][:, cols], sd[name][r][:, cols]),
                        "mean_log_multiplier_vs_A": float(np.mean(np.log(w[name][r][:, cols] / w[A][r][:, cols]))),
                    })
                for a, b in CONTRASTS:
                    for score, values in (("nlpd", nlpd), ("crps", crps)):
                        row_sums = (values[a] - values[b])[:, cols].sum(axis=1)
                        sums = np.bincount(day_index, weights=row_sums * r, minlength=unique_days.size)
                        counts = np.bincount(day_index, weights=r.astype(float), minlength=unique_days.size) * len(cols)
                        stratum_contrasts.append({
                            "season": season, "condition": variable, "bin": value, "scope": scope,
                            "configuration_a": a, "configuration_b": b, "score": score,
                            "n_timesteps": int(r.sum()), **inference.stratum_test(sums, counts)})
    pd.DataFrame(stratum_metrics).to_csv(out / "metrics_by_condition.csv", index=False)
    pd.DataFrame(stratum_contrasts).to_csv(out / "contrasts_by_condition.csv", index=False)

    # ---- calibration diagnostics
    ev.reliability_table(y, configs, scopes).assign(season=season).to_csv(out / "reliability.csv", index=False)
    ev.pit_histogram(y, configs, scopes).assign(season=season).to_csv(out / "pit_histogram.csv", index=False)
    binned, correlations = ev.error_vs_uncertainty(y, configs, days, scopes)
    binned.assign(season=season).to_csv(out / "error_vs_uncertainty_binned.csv", index=False)
    correlations.assign(season=season).to_csv(out / "error_vs_uncertainty_correlations.csv", index=False)

    # ---- variance components, temporal variability, standardized residuals
    components = []
    for name in CONFIG_NAMES:
        total = v_lat + w[name]
        log_sd = np.log(sd[name])
        within_day = np.mean([log_sd[days == d].std(axis=0).mean() for d in unique_days])
        daily_mean = np.array([log_sd[days == d].mean() for d in unique_days])
        z = e / sd[name]
        for scope, cols in scopes.items():
            components.append({
                "season": season, "configuration": name, "scope": scope,
                "mean_latent_variance": float(v_lat[:, cols].mean()),
                "mean_residual_variance": float(w[name][:, cols].mean()),
                "mean_total_variance": float(total[:, cols].mean()),
                "latent_share_mean": float((v_lat[:, cols] / total[:, cols]).mean()),
                "within_day_sd_of_log_sigma": float(within_day) if scope == "all_predicted_buses" else float(
                    np.mean([log_sd[days == d][:, cols].std(axis=0).mean() for d in unique_days])),
                "across_day_sd_of_daily_mean_log_sigma": float(daily_mean.std(ddof=1)),
                "sigma_cv_within_bus": float((sd[name][:, cols].std(axis=0) / sd[name][:, cols].mean(axis=0)).mean()),
                "z_mean": float(z[:, cols].mean()), "z_sd": float(z[:, cols].std()),
                "z_rms": float(np.sqrt((z[:, cols] ** 2).mean())),
                "z_excess_kurtosis": float(stats.kurtosis(z[:, cols].ravel())),
                "z_abs_gt_3_fraction": float((np.abs(z[:, cols]) > 3).mean()),
                **{f"z_q{int(q * 100):02d}": float(np.quantile(z[:, cols], q)) for q in QUANTILES},
            })
    pd.DataFrame(components).to_csv(out / "variance_components_and_residuals.csv", index=False)

    # ---- multipliers (relative to A) and the model-free check of input dependence
    mult_rows = []
    for name in (B, C, D1, D2):
        m = w[name] / w[A]
        mult_rows.append({"season": season, "configuration": name, "scope": "all", "bus": -1,
                          "mean": float(m.mean()), "sd_log": float(np.log(m).std()),
                          **{f"q{int(q * 100):02d}": float(np.quantile(m, q)) for q in QUANTILES}})
        for j, bus in enumerate(targets):
            mult_rows.append({"season": season, "configuration": name, "scope": "bus", "bus": int(bus),
                              "mean": float(m[:, j].mean()), "sd_log": float(np.log(m[:, j]).std()),
                              **{f"q{int(q * 100):02d}": float(np.quantile(m[:, j], q)) for q in QUANTILES}})
    pd.DataFrame(mult_rows).to_csv(out / "multipliers.csv", index=False)
    profile = pd.DataFrame({"hour": np.repeat(hour, nb), "day_of_year": np.repeat(days, nb),
                            **{f"multiplier_{n}": (w[n] / w[A]).ravel() for n in (B, C, D1, D2)}})
    profile.groupby("hour").mean(numeric_only=True).drop(columns="day_of_year").reset_index().assign(
        season=season).to_csv(out / "multiplier_by_hour.csv", index=False)
    # If w_B(x) captures real input dependence, A's squared standardized error rises with B's
    # predicted variance ratio; the expected ratio is (v_lat + w_B)/(v_lat + w_A).
    ratio = ((v_lat + w[B]) / (v_lat + w[A])).ravel()
    z2_A = ((e / sd[A]) ** 2).ravel()
    order = np.argsort(ratio, kind="stable")
    check_rows = []
    for k, chunk in enumerate(np.array_split(order, 10)):
        check_rows.append({"season": season, "decile": k, "n": int(len(chunk)),
                           "predicted_variance_ratio_B_over_A": float(ratio[chunk].mean()),
                           "observed_mean_z2_under_A": float(z2_A[chunk].mean()),
                           "observed_mean_z2_under_B": float(((e / sd[B]) ** 2).ravel()[chunk].mean())})
    check = pd.DataFrame(check_rows)
    check.to_csv(out / "input_dependence_check.csv", index=False)
    rho = stats.spearmanr(ratio, z2_A).statistic
    # day-level rank correlation (robust to within-day dependence): daily mean ratio vs daily mean z2_A
    day_ratio = np.array([ratio.reshape(T, nb)[days == d].mean() for d in unique_days])
    day_z2 = np.array([z2_A.reshape(T, nb)[days == d].mean() for d in unique_days])
    slope = float(np.polyfit(np.log(check["predicted_variance_ratio_B_over_A"]),
                             np.log(check["observed_mean_z2_under_A"]), 1)[0])

    # ---- representative days (rule fixed in code before the evaluation)
    day_index = pd.DataFrame({"day_of_year": days, "load": conditions["true_total_load_mw"],
                              "pv": conditions["true_pv_generation_mw"], "vmin": conditions["true_min_vm_pu"],
                              "reverse": conditions["reverse_flow_trafo"].astype(int)}).groupby("day_of_year").agg(
        load=("load", "mean"), pv=("pv", "mean"), vmin=("vmin", "min"), reverse=("reverse", "sum"))
    dd = daily[(daily["configuration"] == B) & (daily["scope"] == "all_predicted_buses")].set_index("day_of_year")["nlpd"] - \
        daily[(daily["configuration"] == A) & (daily["scope"] == "all_predicted_buses")].set_index("day_of_year")["nlpd"]
    representative = {"highest_mean_load": int(day_index["load"].idxmax()),
                      "highest_mean_pv": int(day_index["pv"].idxmax()),
                      "lowest_min_voltage": int(day_index["vmin"].idxmin()),
                      "median_B_minus_A_nlpd": int((dd - dd.median()).abs().idxmin()),
                      "best_B_minus_A_nlpd": int(dd.idxmin()), "worst_B_minus_A_nlpd": int(dd.idxmax())}
    if day_index["reverse"].max() > 0:
        representative["most_reverse_flow_steps"] = int(day_index["reverse"].idxmax())

    # ---- predictions (long format)
    frame = pd.DataFrame({
        "day_of_year": np.repeat(days, nb).astype(np.int16),
        "step_in_day": np.repeat(meta["step_in_day"].astype(int).to_numpy(), nb).astype(np.int16),
        "simbench_step": np.repeat(meta["simbench_step"].astype(int).to_numpy(), nb).astype(np.int32),
        "timestamp": np.repeat(meta["timestamp"].astype(str).to_numpy(), nb),
        "bus": np.tile(np.asarray(targets, int), T).astype(np.int16),
        "measured_flag": np.tile([b in set(layout["measured_buses"]) for b in targets], T),
        "y_true": y.ravel(), "mean": mu.ravel(), "v_lat": v_lat.ravel().astype(np.float32),
        **{f"w_{name.split('_')[0]}": w[name].ravel().astype(np.float32) for name in CONFIG_NAMES},
    })
    frame.to_parquet(out / f"{dataset_label}_predictions.parquet", index=False, compression="zstd")

    summary = {
        "season": season, "dataset": dataset_label, "n_days": int(len(unique_days)), "n_timesteps": int(T),
        "n_buses": int(nb), "days": [int(d) for d in unique_days], "checks": checks, "kappa_D2": extra["kappa_D2"],
        "feature_clipped_fraction": extra["clipped_fraction"],
        "selected": {name: record["models"][name]["spec"]["label"] for name in (B, C, D1)},
        "primary": primary,
        "input_dependence": {"spearman_rho_ratio_vs_z2_A_rows": float(rho),
                             "spearman_rho_daily_mean_ratio_vs_daily_mean_z2_A": float(
                                 stats.spearmanr(day_ratio, day_z2).statistic) if np.ptp(day_ratio) > 0 else float("nan"),
                             "log_log_slope_decile_z2_A_on_predicted_ratio": slope},
        "representative_days": representative,
        "reverse_flow_steps_trafo": int(conditions["reverse_flow_trafo"].sum()),
        "reverse_flow_steps_aggregated": int(conditions["reverse_flow_aggregated"].sum()),
    }
    write_json(out / "summary.json", summary)
    summary["_pooled"], summary["_contrasts"] = pooled, contrasts
    log(f"[{season}] {dataset_label}: B-A NLPD {primary['mean_difference']:+.5f} "
        f"(HAC SE {primary['hac_se']:.5f}, p {primary['p_value']:.3g}); kappa_D2 {extra['kappa_D2']:.3f}")
    return summary, daily


# ---------------------------------------------------------------------------
# Across seasons
# ---------------------------------------------------------------------------

def pooled_primary(daily_by_season, seasons, label):
    """Mean over all test days of the given seasons; SE from per-season HAC variances; season-stratified bootstrap."""
    series = {}
    for s in seasons:
        d = daily_by_season[s]
        da = d[(d["configuration"] == B) & (d["scope"] == "all_predicted_buses")].set_index("day_of_year").sort_index()
        db = d[(d["configuration"] == A) & (d["scope"] == "all_predicted_buses")].set_index("day_of_year").sort_index()
        series[s] = {score: (da[score] - db[score]).to_numpy() for score in ("nlpd", "crps")}
    rows = []
    for score in ("nlpd", "crps"):
        n = np.array([series[s][score].size for s in seasons], float)
        means = np.array([series[s][score].mean() for s in seasons])
        var = np.array([inference.hac_variance_of_mean(series[s][score], protocol.hac_lag(int(k)))
                        for s, k in zip(seasons, n)])
        weights = n / n.sum()
        mean = float(np.dot(weights, means))
        se = float(math.sqrt(np.dot(weights ** 2, var)))
        df = int(n.sum() - len(seasons))
        t = mean / se
        boots = sum(weights[i] * inference.block_bootstrap_mean(series[s][score], seed=protocol.BOOTSTRAP_SEED + i)
                    for i, s in enumerate(seasons))
        rows.append({"pool": label, "seasons": "+".join(seasons), "score": score, "n_days": int(n.sum()),
                     "mean_difference_B_minus_A": mean, "hac_se": se, "t_statistic": t,
                     "p_value": float(2 * stats.t.sf(abs(t), df)), "ci95_low": float(np.quantile(boots, 0.025)),
                     "ci95_high": float(np.quantile(boots, 0.975))})
    return rows


def compare_original_winter(arrays, w, out, log=print):
    """Original (protocol-deviating) winter models vs the corrected winter models on the same test steps."""
    path = ORIGINAL_WINTER / "predictions" / "test_predictions.parquet"
    if not path.exists():
        log("original winter predictions not found; comparison skipped")
        return None
    old = pd.read_parquet(path).sort_values(["simbench_step", "bus"])
    steps = arrays["meta"]["simbench_step"].astype(int).to_numpy()
    targets = [int(b) for b in arrays["layout"]["target_buses"]]
    wide = {c: old.pivot(index="simbench_step", columns="bus", values=c).loc[steps, targets].to_numpy(float)
            for c in ("y_true", "mean", "v_latent", "w_A", "w_B", "w_C")}
    consistency = {
        "max_abs_y_true_difference": float(np.max(np.abs(wide["y_true"] - arrays["y"]))),
        "max_abs_mean_difference": float(np.max(np.abs(wide["mean"] - arrays["mean"]))),
        "max_rel_v_lat_difference": float(np.max(np.abs(wide["v_latent"] - arrays["v_lat"]) /
                                                 np.maximum(arrays["v_lat"], 1e-300))),
        "max_rel_w_A_difference": float(np.max(np.abs(wide["w_A"] - w[A]) / w[A])),
    }
    days = arrays["meta"]["day_of_year"].astype(int).to_numpy() if "day_of_year" in arrays["meta"] else \
        arrays["meta"]["day"].astype(int).to_numpy()
    unique_days = np.unique(days)
    y = arrays["y"]
    variants = {
        "original_A": (wide["mean"], wide["v_latent"], wide["w_A"]),
        "original_B": (wide["mean"], wide["v_latent"], wide["w_B"]),
        "original_C": (wide["mean"], wide["v_latent"], wide["w_C"]),
        "corrected_A": (arrays["mean"], arrays["v_lat"], w[A]),
        "corrected_B": (arrays["mean"], arrays["v_lat"], w[B]),
        "corrected_C": (arrays["mean"], arrays["v_lat"], w[C]),
    }
    rows, daily = [], {}
    for name, (mu, vl, ww) in variants.items():
        sd = np.sqrt(vl + ww)
        rows.append({"variant": name, **marginal_metrics(y, mu, sd)})
        daily[name] = {s: np.array([f(y[days == d], mu[days == d], sd[days == d]).mean() for d in unique_days])
                       for s, f in (("nlpd", gaussian_nlpd), ("crps", gaussian_crps))}
    tests = []
    for a, b in (("corrected_B", "original_B"), ("original_B", "original_A"), ("corrected_B", "corrected_A"),
                 ("corrected_C", "original_C")):
        for score in ("nlpd", "crps"):
            tests.append({"variant_a": a, "variant_b": b, "score": score,
                          **inference.paired_test(daily[a][score] - daily[b][score])})
    m_old, m_new = wide["w_B"] / wide["w_A"], w[B] / w[A]
    result = {"consistency_of_shared_arrays": consistency,
              "multiplier_correlation_original_vs_corrected_B": float(np.corrcoef(np.log(m_old).ravel(),
                                                                                    np.log(m_new).ravel())[0, 1]),
              "note": "The winter test days were inspected during the original experiment; both rows are "
                      "re-analyses of previously inspected data."}
    pd.DataFrame(rows).to_csv(out / "winter_original_vs_corrected_metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "winter_original_vs_corrected_tests.csv", index=False)
    write_json(out / "winter_original_vs_corrected.json", result)
    return result


def cross_season_models(records):
    rows = []
    for season, record in records.items():
        for name in (B, C, D1):
            m = record["models"][name]
            spec = m["spec"]
            gamma = m["gamma"]
            delta = np.asarray(m["delta"], float) if len(m["delta"]) else np.zeros((len(m["intercept_c"]), 0))
            rows.append({"season": season, "configuration": name, "label": spec["label"],
                         "structure": spec["structure"], "features": "+".join(spec["features"]) or "none",
                         "lam_int": spec["lam_int"], "lam_shared": spec["lam_shared"], "lam_dev": spec["lam_dev"],
                         "shared_slopes": json.dumps([round(float(g), 6) for g in gamma]),
                         "bus_deviation_sd": float(delta.std()) if delta.size else 0.0,
                         "mean_intercept_c": float(np.mean(m["intercept_c"])),
                         "feature_scale": json.dumps(m["feature_transform"]["scale"]) if m["feature_transform"] else "[]"})
        summary = record["selection_summary"]
        rows.append({"season": season, "configuration": "development_verdict", "label": summary["B_label"],
                     "structure": "", "features": "", "lam_int": summary["stage_a_lam_int_star"], "lam_shared": "",
                     "lam_dev": "", "shared_slopes": json.dumps(summary["verdict"]), "bus_deviation_sd": float("nan"),
                     "mean_intercept_c": float("nan"), "feature_scale": ""})
    return pd.DataFrame(rows)


def across_seasons(seasons, summaries, daily, records, overall, winter_arrays=None, log=print):
    """Holm adjustment, pooled primary analyses, cross-season tables and the original-winter comparison."""
    overall.mkdir(parents=True, exist_ok=True)
    adjusted = inference.holm([summaries[s]["primary"]["p_value"] for s in seasons])
    primary_rows = []
    for s, p_adj in zip(seasons, adjusted):
        r = summaries[s]["primary"]
        primary_rows.append({"season": s, "test_data_status": "previously inspected (re-analysis)" if s == "winter"
                             else "untouched", "B_label": summaries[s]["selected"][B], **{k: r[k] for k in (
                                 "n_days", "mean_difference", "hac_se", "hac_lag", "t_statistic", "p_value",
                                 "ci95_low", "ci95_high", "days_negative", "days_positive", "lag1_autocorrelation",
                                 "effective_n_days")}, "p_holm": float(p_adj),
                             "significant_holm_alpha_0.05": bool(p_adj < protocol.ALPHA)})
    pd.DataFrame(primary_rows).to_csv(overall / "primary_endpoint.csv", index=False)
    untouched = tuple(s for s in seasons if s != "winter")
    pooled = (pooled_primary(daily, untouched, "untouched seasons") if untouched else []) + \
        pooled_primary(daily, tuple(seasons), "all four seasons")
    pd.DataFrame(pooled).to_csv(overall / "pooled_primary.csv", index=False)
    pd.concat([summaries[s]["_pooled"] for s in seasons]).to_csv(overall / "metrics_pooled_all_seasons.csv", index=False)
    pd.concat([summaries[s]["_contrasts"] for s in seasons]).to_csv(overall / "contrasts_all_seasons.csv", index=False)
    cross_season_models(records).to_csv(overall / "cross_season_models.csv", index=False)
    return compare_original_winter(*winter_arrays, overall, log) if winter_arrays else None


def run(seasons=protocol.SEASONS, log=print):
    """The final evaluation. Refuses to run unless the four-season freeze verifies."""
    verification = freeze.verify_freeze()  # raises FreezeError
    isolation.unlock_test_data(verification)
    if tuple(seasons) != tuple(protocol.SEASONS):
        raise ValueError("The pre-registered evaluation covers all four seasons in one run.")
    quiet_warnings()
    t0 = time.perf_counter()
    summaries, daily, records = {}, {}, {}
    winter_arrays = None
    for season in seasons:
        record = frozen.load(season)
        records[season] = record
        model, _, reproduction = reproduce_gp(season, record, log)
        arrays = test_arrays(season, model, record, log)
        w, extra = configurations(arrays, record)
        out = paths.evaluation_directory(season)
        summaries[season], daily[season] = analyse(season, arrays, w, extra, record, out, log)
        summaries[season]["gp_reproduction"] = reproduction
        summaries[season]["zero_injection_test_check"] = arrays["zi_check"]
        summaries[season]["decomposition_max_relative_deviation"] = arrays["decomposition_max_relative_deviation"]
        write_json(out / "summary.json", {k: v for k, v in summaries[season].items() if not k.startswith("_")})
        if season == "winter":
            winter_arrays = (arrays, w)
    comparison = across_seasons(seasons, summaries, daily, records, paths.overall_directory(), winter_arrays, log)
    write_json(paths.overall_directory() / "evaluation_manifest.json", {
        "experiment": paths.EXPERIMENT, "phase": "evaluation", "package_version": __version__, "git": git_state(),
        "packages": package_versions(), "protocol_hash": protocol.protocol_hash(), "freeze": verification,
        "seasons": list(seasons), "runtime_seconds": round(time.perf_counter() - t0, 1),
        "winter_comparison_available": comparison is not None,
        "note": "Single pre-registered evaluation run; no model, parameter or rule was changed after it.",
    })
    log(f"evaluation finished in {time.perf_counter() - t0:.0f} s")
    return summaries
