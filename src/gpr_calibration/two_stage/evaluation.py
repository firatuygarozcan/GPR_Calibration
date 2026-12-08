"""Test-day evaluation of models A, B, C (all definitions fixed in PROTOCOL.md).

Every function takes ``preds = {model: (mu (T, 43), sd (T, 43))}``, the truth
``y (T, 43)``, the day of every row and the experiment layout. Columns follow
the layout's target-bus order.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ..scoring import gaussian_crps, gaussian_nlpd, interval_multiplier, marginal_metrics
from .config import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CALIBRATION_BINS,
    COVERAGE_LEVELS,
    DAILY_RMS_Z_BAND,
    MODEL_A,
    MODEL_B,
    MODEL_C,
    RELIABILITY_LEVELS,
    SCOPES,
    SIGMA_RATIO_EDGES,
)

DIFFERENCE_PAIRS = ((MODEL_C, MODEL_B), (MODEL_C, MODEL_A), (MODEL_B, MODEL_A))


def scope_columns(layout):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    return {
        "all_buses": np.arange(len(targets)),
        "unmeasured": np.asarray([i for i, b in enumerate(targets) if b not in measured], int),
        "measured": np.asarray([i for i, b in enumerate(targets) if b in measured], int),
    }


def _metrics(y, mu, sd, levels=COVERAGE_LEVELS):
    y, mu, sd = (np.asarray(a, float).ravel() for a in (y, mu, sd))
    out = marginal_metrics(y, mu, sd, levels)
    out["rms_std"] = float(np.sqrt(np.mean(sd * sd)))
    out["nlpd_median"] = float(np.median(gaussian_nlpd(y, mu, sd)))
    return out


# ---------------------------------------------------------------------------
# Pooled, reliability, per bus, per day
# ---------------------------------------------------------------------------


def pooled_table(preds, y, layout, mask=None, subset_label="all_predictions"):
    rows = []
    for scope, cols in scope_columns(layout).items():
        for model, (mu, sd) in preds.items():
            keep = np.ones_like(y, bool) if mask is None else ~mask
            k = keep[:, cols]
            rows.append({"model": model, "scope": scope, "subset": subset_label, "n_buses": int(len(cols)),
                         **_metrics(y[:, cols][k], mu[:, cols][k], sd[:, cols][k])})
    return pd.DataFrame(rows)


def reliability_table(preds, y, layout, levels=RELIABILITY_LEVELS):
    rows = []
    for scope, cols in scope_columns(layout).items():
        for model, (mu, sd) in preds.items():
            yy, mm, ss = y[:, cols], mu[:, cols], sd[:, cols]
            for level in levels:
                k = interval_multiplier(level)
                inside = (yy >= mm - k * ss) & (yy <= mm + k * ss)
                rows.append({"model": model, "scope": scope, "nominal": float(level),
                             "empirical": float(inside.mean()), "mean_width": float((2 * k * ss).mean())})
    return pd.DataFrame(rows)


def bus_table(preds, y, layout):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    rows = []
    for model, (mu, sd) in preds.items():
        for j, bus in enumerate(targets):
            rows.append({"model": model, "bus": int(bus), "bus_name": layout["bus_names"][int(bus)],
                         "measured_flag": int(bus) in measured, **_metrics(y[:, j], mu[:, j], sd[:, j])})
    return pd.DataFrame(rows)


def daily_table(preds, y, days, layout):
    rows = []
    for scope, cols in scope_columns(layout).items():
        for model, (mu, sd) in preds.items():
            for day in np.unique(days):
                r = days == day
                m = _metrics(y[r][:, cols], mu[r][:, cols], sd[r][:, cols])
                rows.append({"model": model, "scope": scope, "day_of_year": int(day), **m})
    return pd.DataFrame(rows)


def daily_bus_arrays(preds, y, days):
    """Per model: daily RMSE and daily RMS sigma, each (n_days, 43)."""
    unique = np.unique(days)
    out = {}
    for model, (mu, sd) in preds.items():
        e2 = (y - mu) ** 2
        rmse = np.vstack([np.sqrt(e2[days == d].mean(axis=0)) for d in unique])
        rms_sd = np.vstack([np.sqrt((sd[days == d] ** 2).mean(axis=0)) for d in unique])
        out[model] = (rmse, rms_sd)
    return unique, out


def calibration_summary(bus, daily, preds, y, days, layout):
    """Per-bus and daily calibration summaries and day-level uncertainty/error association."""
    cols_by_scope = scope_columns(layout)
    targets = layout["target_buses"]
    _, daily_bus = daily_bus_arrays(preds, y, days)
    rows = []
    for scope, cols in cols_by_scope.items():
        buses = set(int(targets[c]) for c in cols)
        for model in preds:
            b = bus[(bus["model"] == model) & bus["bus"].isin(buses)]
            d = daily[(daily["model"] == model) & (daily["scope"] == scope)]
            rmse_db, sd_db = daily_bus[model]
            rho_bus = [stats.spearmanr(sd_db[:, c], rmse_db[:, c]).statistic for c in cols]
            low, high = DAILY_RMS_Z_BAND
            rows.append({
                "model": model, "scope": scope,
                "bus_mean_abs_log_rms_z": float(np.mean(np.abs(np.log(b["z_rms"])))),
                "bus_median_rms_z": float(np.median(b["z_rms"])),
                "bus_min_rms_z": float(b["z_rms"].min()), "bus_max_rms_z": float(b["z_rms"].max()),
                "bus_mean_abs_coverage95_error": float(np.mean(np.abs(b["coverage_95"] - 0.95))),
                "bus_min_coverage95": float(b["coverage_95"].min()), "bus_max_coverage95": float(b["coverage_95"].max()),
                "day_mean_abs_log_rms_z": float(np.mean(np.abs(np.log(d["z_rms"])))),
                "day_fraction_rms_z_in_band": float(((d["z_rms"] >= low) & (d["z_rms"] <= high)).mean()),
                "day_min_rms_z": float(d["z_rms"].min()), "day_max_rms_z": float(d["z_rms"].max()),
                "day_min_coverage95": float(d["coverage_95"].min()),
                "day_spearman_rms_std_vs_rmse_scope": float(stats.spearmanr(d["rms_std"], d["rmse"]).statistic),
                "day_spearman_rms_std_vs_rmse_bus_median": float(np.nanmedian(rho_bus)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Paired day-block bootstrap of differences
# ---------------------------------------------------------------------------


def _day_sums(y, mu, sd, days, unique):
    nlpd = gaussian_nlpd(y, mu, sd)
    crps = gaussian_crps(y, mu, sd)
    z2 = ((y - mu) / sd) ** 2
    k = interval_multiplier(0.95)
    cov = ((y >= mu - k * sd) & (y <= mu + k * sd)).astype(float)
    sums = np.zeros((len(unique), 5))
    for i, d in enumerate(unique):
        r = days == d
        sums[i] = [nlpd[r].sum(), crps[r].sum(), z2[r].sum(), cov[r].sum(), r.sum() * y.shape[1]]
    return sums


def bootstrap_differences(preds, y, days, layout, n_rep=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
                          pairs=DIFFERENCE_PAIRS):
    unique = np.unique(days)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1.0 / len(unique)), size=n_rep).astype(float)
    weights = np.vstack([np.ones(len(unique)), weights])  # row 0 = observed sample
    rows = []
    for scope, cols in scope_columns(layout).items():
        stats_by_model = {}
        for model, (mu, sd) in preds.items():
            s = _day_sums(y[:, cols], mu[:, cols], sd[:, cols], days, unique)
            agg = weights @ s
            n = agg[:, 4]
            stats_by_model[model] = {
                "nlpd": agg[:, 0] / n, "crps": agg[:, 1] / n,
                "abs_log_rms_z": np.abs(0.5 * np.log(agg[:, 2] / n)),
                "abs_coverage95_error": np.abs(agg[:, 3] / n - 0.95),
            }
        for left, right in pairs:
            for metric in ("nlpd", "crps", "abs_log_rms_z", "abs_coverage95_error"):
                diff = stats_by_model[left][metric] - stats_by_model[right][metric]
                boot = diff[1:]
                rows.append({"scope": scope, "comparison": f"{left}-{right}", "metric": metric,
                             "difference": float(diff[0]), "ci95_low": float(np.quantile(boot, 0.025)),
                             "ci95_high": float(np.quantile(boot, 0.975)),
                             "fraction_replicates_below_zero": float((boot < 0).mean()),
                             "n_replicates": int(n_rep), "seed": int(seed), "resampling_unit": "test day"})
    return pd.DataFrame(rows)


def bus_wins(bus, layout, left=MODEL_C, right=MODEL_B):
    rows = []
    for scope, cols in scope_columns(layout).items():
        buses = set(int(layout["target_buses"][c]) for c in cols)
        a = bus[(bus["model"] == left) & bus["bus"].isin(buses)].set_index("bus")
        b = bus[(bus["model"] == right) & bus["bus"].isin(buses)].set_index("bus").loc[a.index]
        rows.append({"scope": scope, "comparison": f"{left} vs {right}", "n_buses": int(len(a)),
                     f"{left}_lower_nlpd": int((a["nlpd"] < b["nlpd"]).sum()),
                     f"{left}_lower_crps": int((a["crps"] < b["crps"]).sum()),
                     f"{left}_coverage95_closer": int(((a["coverage_95"] - 0.95).abs()
                                                       < (b["coverage_95"] - 0.95).abs()).sum()),
                     f"{left}_rms_z_closer_to_1": int((np.abs(np.log(a["z_rms"])) < np.abs(np.log(b["z_rms"]))).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Temporal variability of sigma and its relation to the realized error
# ---------------------------------------------------------------------------


def temporal_table(preds, y, layout):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    rows = []
    for model, (mu, sd) in preds.items():
        abs_e = np.abs(y - mu)
        for j, bus in enumerate(targets):
            s = sd[:, j]
            p5, p95 = np.percentile(s, [5, 95])
            rows.append({"model": model, "bus": int(bus), "measured_flag": int(bus) in measured,
                         "sigma_mean": float(s.mean()), "sigma_cv": float(s.std() / s.mean()),
                         "sigma_p95_over_p5": float(p95 / p5),
                         "spearman_sigma_abs_error": float(stats.spearmanr(s, abs_e[:, j]).statistic)})
    return pd.DataFrame(rows)


def temporal_summary(temporal, layout):
    rows = []
    for scope, cols in scope_columns(layout).items():
        buses = set(int(layout["target_buses"][c]) for c in cols)
        for model, frame in temporal.groupby("model", sort=False):
            f = frame[frame["bus"].isin(buses)]
            rows.append({"model": model, "scope": scope,
                         "median_sigma_cv": float(f["sigma_cv"].median()),
                         "median_sigma_p95_over_p5": float(f["sigma_p95_over_p5"].median()),
                         "median_spearman_sigma_abs_error": float(f["spearman_sigma_abs_error"].median()),
                         "min_spearman_sigma_abs_error": float(f["spearman_sigma_abs_error"].min()),
                         "max_spearman_sigma_abs_error": float(f["spearman_sigma_abs_error"].max()),
                         "n_buses_spearman_positive": int((f["spearman_sigma_abs_error"] > 0).sum()),
                         "n_buses": int(len(f))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibration curves (RMS sigma vs RMSE across uncertainty levels)
# ---------------------------------------------------------------------------


def _binned(sd, e2, n_bins):
    order = np.argsort(sd, kind="mergesort")
    out = []
    for k, idx in enumerate(np.array_split(order, n_bins)):
        out.append((k, len(idx), float((sd[idx] ** 2).sum()), float(e2[idx].sum()),
                    float(sd[idx].min()), float(sd[idx].max())))
    return out


def calibration_curves(preds, y, layout, n_bins=CALIBRATION_BINS):
    rows = []
    for scope, cols in scope_columns(layout).items():
        for model, (mu, sd) in preds.items():
            e2 = (y - mu) ** 2
            for k, n, sv, se, lo, hi in _binned(sd[:, cols].ravel(), e2[:, cols].ravel(), n_bins):
                rows.append({"model": model, "scope": scope, "curve": "pooled", "bin": k, "n": n,
                             "rms_sigma": math.sqrt(sv / n), "rmse": math.sqrt(se / n),
                             "sigma_min": lo, "sigma_max": hi})
            acc = np.zeros((n_bins, 3))
            per_bus_ence = []
            for c in cols:
                bins = _binned(sd[:, c], e2[:, c], n_bins)
                ence = []
                for k, n, sv, se, _, _ in bins:
                    acc[k] += [n, sv, se]
                    ence.append(abs(math.sqrt(sv / n) - math.sqrt(se / n)) / math.sqrt(sv / n))
                per_bus_ence.append(float(np.mean(ence)))
            for k in range(n_bins):
                n, sv, se = acc[k]
                rows.append({"model": model, "scope": scope, "curve": "within_bus", "bin": k, "n": int(n),
                             "rms_sigma": math.sqrt(sv / n), "rmse": math.sqrt(se / n),
                             "sigma_min": np.nan, "sigma_max": np.nan,
                             "per_bus_mean_ence": float(np.mean(per_bus_ence))})
    frame = pd.DataFrame(rows)
    summary = []
    for (model, scope, curve), f in frame.groupby(["model", "scope", "curve"], sort=False):
        ratio = f["rmse"] / f["rms_sigma"]
        summary.append({"model": model, "scope": scope, "curve": curve,
                        "ence": float(np.mean(np.abs(f["rms_sigma"] - f["rmse"]) / f["rms_sigma"])),
                        "rms_sigma_top_over_bottom_bin": float(f["rms_sigma"].iloc[-1] / f["rms_sigma"].iloc[0]),
                        "rmse_top_over_bottom_bin": float(f["rmse"].iloc[-1] / f["rmse"].iloc[0]),
                        "spearman_bin_rms_sigma_vs_rmse": float(stats.spearmanr(f["rms_sigma"], f["rmse"]).statistic),
                        "min_rmse_over_rms_sigma": float(ratio.min()), "max_rmse_over_rms_sigma": float(ratio.max()),
                        "per_bus_mean_ence": float(f["per_bus_mean_ence"].iloc[0]) if curve == "within_bus" else np.nan})
    return frame, pd.DataFrame(summary)


# ---------------------------------------------------------------------------
# Matched-prediction analysis
# ---------------------------------------------------------------------------

N_STRATA = len(SIGMA_RATIO_EDGES) - 1
STRATUM_LABELS = [f"[{SIGMA_RATIO_EDGES[k]:g}, {SIGMA_RATIO_EDGES[k + 1]:g})" for k in range(N_STRATA)]
_FIELDS = ("n_pairs", "sum_sigma_high2", "sum_sigma_low2", "sum_e_high2", "sum_e_low2", "sum_concordance")


def _window_end(sorted_mu, delta, start, stop):
    """Exclusive end of a search window that contains every partner within ``delta`` (slightly widened)."""
    widen = abs(delta) * 1e-9 + np.spacing(np.abs(sorted_mu[start:stop]) + abs(delta)) * 4
    return np.searchsorted(sorted_mu, sorted_mu[start:stop] + delta + widen, side="right")


def _pair_indices(sorted_mu, delta, start, stop):
    """Pairs (k, j), start <= k < stop, j > k, |sorted_mu[j] - sorted_mu[k]| <= delta (sorted positions)."""
    k = np.arange(start, stop)
    counts = _window_end(sorted_mu, delta, start, stop) - k - 1
    total = int(counts.sum())
    first = np.repeat(k, counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    second = first + 1 + offsets
    keep = (sorted_mu[second] - sorted_mu[first]) <= delta  # exact criterion
    return first[keep], second[keep]


def matched_pair_sums(mu, sd, e, days, delta, chunk_pairs=4_000_000):
    """Accumulate pair statistics per sigma-ratio stratum, for all pairs and cross-day pairs only."""
    n = len(mu)
    order = np.argsort(mu, kind="mergesort")
    m = mu[order]
    out = {subset: np.zeros((len(_FIELDS), N_STRATA)) for subset in ("all_pairs", "cross_day_pairs")}
    inner_edges = np.asarray(SIGMA_RATIO_EDGES[1:-1], float)
    counts = _window_end(m, delta, 0, n) - np.arange(n) - 1
    cum = np.cumsum(counts)
    start = 0
    while start < n:
        limit = (cum[start - 1] if start else 0) + chunk_pairs
        stop = max(start + 1, int(np.searchsorted(cum, limit, side="right")))
        stop = min(stop, n)
        first, second = _pair_indices(m, delta, start, stop)
        start = stop
        if first.size == 0:
            continue
        a, b = order[first], order[second]
        sa, sb, ea, eb = sd[a], sd[b], np.abs(e[a]), np.abs(e[b])
        valid = sa != sb
        a_high = sa > sb
        sh, sl = np.where(a_high, sa, sb), np.where(a_high, sb, sa)
        eh, el = np.where(a_high, ea, eb), np.where(a_high, eb, ea)
        conc = (eh > el) + 0.5 * (eh == el)
        stratum = np.searchsorted(inner_edges, sh / sl, side="right")
        cross = days[a] != days[b]
        for subset, keep in (("all_pairs", valid), ("cross_day_pairs", valid & cross)):
            s = stratum[keep]
            values = (np.ones(s.size), sh[keep] ** 2, sl[keep] ** 2, eh[keep] ** 2, el[keep] ** 2, conc[keep])
            for f, v in enumerate(values):
                out[subset][f] += np.bincount(s, weights=v, minlength=N_STRATA)
    return out


def _ratios(sums):
    n = sums[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n_pairs": n, "predicted_sigma_ratio": np.sqrt(sums[1] / sums[2]),
                "realized_rmse_ratio": np.sqrt(sums[3] / sums[4]), "concordance": sums[5] / n}


def matched_analysis(preds, y, days, layout, delta):
    """``delta``: per-bus matching tolerance (43,). Returns per-bus rows and pooled/median summaries."""
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    per_bus = []
    sums_store = {}
    for model, (mu, sd) in preds.items():
        e = y - mu
        for j, bus in enumerate(targets):
            sums = matched_pair_sums(mu[:, j], sd[:, j], e[:, j], days, float(delta[j]))
            sums_store[(model, j)] = sums
            for subset, s in sums.items():
                for label, block in [("overall", s.sum(axis=1, keepdims=True))] + [
                        (STRATUM_LABELS[k], s[:, k:k + 1]) for k in range(N_STRATA)]:
                    r = _ratios(block[:, 0])
                    per_bus.append({"model": model, "bus": int(bus), "measured_flag": int(bus) in measured,
                                    "subset": subset, "sigma_ratio_stratum": label, "delta_pu": float(delta[j]),
                                    **{k: float(v) for k, v in r.items()}})
    per_bus = pd.DataFrame(per_bus)
    pooled = []
    for scope, cols in scope_columns(layout).items():
        buses = set(int(targets[c]) for c in cols)
        for model in preds:
            for subset in ("all_pairs", "cross_day_pairs"):
                total = sum(sums_store[(model, c)][subset] for c in cols)
                for label, block in [("overall", total.sum(axis=1))] + [
                        (STRATUM_LABELS[k], total[:, k]) for k in range(N_STRATA)]:
                    r = _ratios(block)
                    f = per_bus[(per_bus["model"] == model) & (per_bus["subset"] == subset)
                                & (per_bus["sigma_ratio_stratum"] == label) & per_bus["bus"].isin(buses)
                                & (per_bus["n_pairs"] > 0)]
                    pooled.append({"model": model, "scope": scope, "subset": subset, "sigma_ratio_stratum": label,
                                   **{k: float(v) for k, v in r.items()},
                                   "n_buses_with_pairs": int(len(f)),
                                   "bus_median_concordance": float(f["concordance"].median()) if len(f) else np.nan,
                                   "bus_median_predicted_sigma_ratio": float(f["predicted_sigma_ratio"].median()) if len(f) else np.nan,
                                   "bus_median_realized_rmse_ratio": float(f["realized_rmse_ratio"].median()) if len(f) else np.nan})
    return per_bus, pd.DataFrame(pooled)
