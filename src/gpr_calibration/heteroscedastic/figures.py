"""Static figures of the heteroscedasticity experiment (PNG), built from the exported results.

Colours: categorical slots 1-3 of the reference palette (validated all-pairs):
blue = A (homoscedastic), orange = B (heteroscedastic), aqua = C (constant
re-estimated control); the historical A0 is a de-emphasized gray. Every
multi-series panel has a legend. Representative buses/days are chosen by fixed
rules (``representative_selection``), not by inspection.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from scipy import stats  # noqa: E402

A0, A, B, C = "A0_homoscedastic_original_inputs", "A_homoscedastic", "B_heteroscedastic", "C_constant_refit"
COLORS = {A: "#257de0", B: "#f47230", C: "#00b894", A0: "#9c9c9c"}
SHORT = {A: "A homoscedastic", B: "B heteroscedastic", C: "C constant refit", A0: "A0 original inputs"}
INK, MUTED, GRID, SURFACE, TRUTH = "#191919", "#666666", "#e7e7e7", "#ffffff", "#191919"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f07a7b", "#a32b2c"])
Z95 = 1.96


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(nrows, ncols, width, height, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), facecolor=SURFACE, constrained_layout=True,
                             squeeze=False, **kw)
    for ax in axes.ravel():
        _style(ax)
    return fig, axes


def _title(ax, text):
    ax.set_title(text, color=INK, fontsize=8.5, loc="left")


def _label(ax, x=None, y=None):
    if x:
        ax.set_xlabel(x, color=MUTED, fontsize=8)
    if y:
        ax.set_ylabel(y, color=MUTED, fontsize=8)


def bus_label(bus, name):
    return f"{int(bus)} | {str(name).replace('LV4.101 ', '')}"


def _save(fig, out, name):
    path = Path(out) / "figures" / name
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path.name


def load(out):
    out = Path(out)
    pred = pd.read_parquet(out / "predictions" / "test_predictions.parquet")
    pred["e"] = pred["y_true"] - pred["mean"]
    for k in ("A", "B", "C"):
        pred[f"sd_{k}"] = np.sqrt(pred["v_latent"] + pred[f"w_{k}"])
    cond = pd.read_parquet(out / "features" / "test_ground_truth_conditions.parquet")
    feats = pd.read_parquet(out / "features" / "test_features.parquet")
    return pred, cond, feats


def representative_selection(pred, cond, out):
    """Fixed selection rules (documented in the report)."""
    daily_load = cond.groupby("day_of_year")["true_total_load_mw"].mean()
    reverse = cond.groupby("day_of_year")["reverse_power_flow"].sum()
    bus = pd.read_csv(Path(out) / "metrics" / "bus_metrics.csv")
    bus = bus[bus["configuration"] == A]
    meas = bus[bus["measured_flag"] & ~bus["zero_injection_flag"]].sort_values("rmse")
    unmeas = bus[~bus["measured_flag"] & ~bus["zero_injection_flag"]].sort_values("rmse")
    zi_m = bus[bus["measured_flag"] & bus["zero_injection_flag"]].sort_values("bus")
    zi_u = bus[~bus["measured_flag"] & bus["zero_injection_flag"]].sort_values("bus")
    buses = [
        ("measured (median RMSE)", int(meas.iloc[len(meas) // 2]["bus"])),
        ("unmeasured (largest RMSE)", int(unmeas.iloc[-1]["bus"])),
        ("zero-injection, measured", int(zi_m.iloc[0]["bus"])),
        ("zero-injection, unmeasured", int(zi_u.iloc[0]["bus"])),
    ]
    days = [("highest mean load", int(daily_load.idxmax())), ("lowest mean load", int(daily_load.idxmin()))]
    if reverse.max() > 0:
        day = int(reverse.idxmax())
        if day in {d for _, d in days}:
            days = [(f"{label}; also most reverse-power-flow steps" if d == day else label, d) for label, d in days]
        else:
            days.append(("most reverse-power-flow steps", day))
    return buses, days


def _day_bus(pred, day, bus):
    part = pred[(pred["day_of_year"] == day) & (pred["bus"] == bus)].sort_values("step_in_day")
    return part, part["step_in_day"].to_numpy() / 4.0


def fig_daily_predictions(pred, buses, day, day_label, out, name):
    fig, axes = _fig(2, len(buses), 13.5, 5.6, sharex=True)
    for j, (role, bus) in enumerate(buses):
        part, hours = _day_bus(pred, day, bus)
        ax = axes[0, j]
        for k, cfg in (("A", A), ("B", B)):
            lo, hi = part["mean"] - Z95 * part[f"sd_{k}"], part["mean"] + Z95 * part[f"sd_{k}"]
            ax.fill_between(hours, lo, hi, color=COLORS[cfg], alpha=0.10, linewidth=0)
            ax.plot(hours, lo, color=COLORS[cfg], linewidth=1.0)
            ax.plot(hours, hi, color=COLORS[cfg], linewidth=1.0, label=f"95 % PI {SHORT[cfg]}")
        ax.plot(hours, part["mean"], color=MUTED, linewidth=1.2, label="GP mean (A = B)")
        ax.plot(hours, part["y_true"], color=TRUTH, linewidth=1.6, label="ground truth")
        _title(ax, f"{bus_label(bus, part['simbench_name'].iloc[0])}\n{role}")
        ax2 = axes[1, j]
        ax2.axhline(0, color="#c2c2c2", linewidth=0.8)
        for k, cfg in (("A", A), ("B", B)):
            half = Z95 * part[f"sd_{k}"] * 1e3
            ax2.fill_between(hours, -half, half, color=COLORS[cfg], alpha=0.10, linewidth=0)
            ax2.plot(hours, half, color=COLORS[cfg], linewidth=1.0, label=f"±1.96 σ {SHORT[cfg]}")
            ax2.plot(hours, -half, color=COLORS[cfg], linewidth=1.0)
        ax2.plot(hours, part["e"] * 1e3, color=TRUTH, linewidth=1.2, label="truth − mean")
        _label(ax2, "hour of day")
        if j == 0:
            _label(ax, y="|V| (p.u.)")
            _label(ax2, y="truth − mean (10⁻³ p.u.)")
    lims = [min(ax.get_ylim()[0] for ax in axes[1]), max(ax.get_ylim()[1] for ax in axes[1])]
    for ax in axes[1]:
        ax.set_ylim(lims)
    axes[0, 0].legend(fontsize=6.5, frameon=False, loc="best")
    axes[1, 0].legend(fontsize=6.5, frameon=False, loc="best")
    fig.suptitle(f"Test day {day} ({day_label}): |V| prediction and 95 % intervals, A vs B. Bottom row: same "
                 f"intervals relative to the mean (identical y-limits across buses)", color=INK, fontsize=9)
    return _save(fig, out, name)


def fig_decomposition(pred, buses, day, out, name):
    sel = [buses[1], buses[3]]
    fig, axes = _fig(2, 2, 11.5, 6.2, sharex=True)
    for j, (role, bus) in enumerate(sel):
        part, hours = _day_bus(pred, day, bus)
        ax = axes[0, j]
        series = [("latent v_lat (A = B)", part["v_latent"], "#6a4ce2"),
                  ("residual w_i, original (A)", part["w_A"], COLORS[A]),
                  ("residual w_i(x), heteroscedastic (B)", part["w_B"], COLORS[B]),
                  ("total A = v_lat + w_i", part["v_latent"] + part["w_A"], "#0f4a96"),
                  ("total B = v_lat + w_i(x)", part["v_latent"] + part["w_B"], "#a64a14")]
        for label, values, color in series:
            ax.plot(hours, values.to_numpy() * 1e8, color=color, linewidth=1.6, label=label)
        _title(ax, f"{bus_label(bus, part['simbench_name'].iloc[0])} ({role}): variance components")
        _label(ax, y="variance (10⁻⁸ p.u.²)")
        ax.set_ylim(bottom=0)
        ax2 = axes[1, j]
        for k, cfg in (("A", A), ("B", B)):
            share = 100 * part["v_latent"] / (part["v_latent"] + part[f"w_{k}"])
            ax2.plot(hours, share, color=COLORS[cfg], linewidth=1.6, label=f"latent share of total, {SHORT[cfg]}")
        _title(ax2, "percentage contribution of the latent variance (residual = 100 % − latent)")
        _label(ax2, "hour of day", "latent share (%)")
        ax2.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    axes[1, 0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Uncertainty decomposition on test day {day} (variances, not standard deviations)", color=INK, fontsize=9)
    return _save(fig, out, name)


def fig_error_vs_sd(pred, buses, day, out, name):
    binned = pd.read_csv(Path(out) / "metrics" / "error_vs_uncertainty_binned.csv")
    fig, axes = _fig(1, 3, 13.5, 3.8)
    role, bus = buses[1]
    part, hours = _day_bus(pred, day, bus)
    ax = axes[0, 0]
    ax.plot(hours, np.abs(part["e"]) * 1e3, color=TRUTH, linewidth=1.0, label="|truth − mean|")
    for k, cfg in (("A", A), ("B", B)):
        ax.plot(hours, part[f"sd_{k}"] * 1e3, color=COLORS[cfg], linewidth=1.8, label=f"σ {SHORT[cfg]}")
    _title(ax, f"{bus_label(bus, part['simbench_name'].iloc[0])}, test day {day}")
    _label(ax, "hour of day", "10⁻³ p.u.")
    ax.legend(fontsize=6.5, frameon=False)
    for ax, scope in ((axes[0, 1], "all_predicted_buses"), (axes[0, 2], "unmeasured")):
        part_b = binned[binned["scope"] == scope]
        top = 0
        for cfg in (A, B, C):
            p = part_b[part_b["configuration"] == cfg]
            ax.plot(p["rmv"] * 1e3, p["rmse"] * 1e3, color=COLORS[cfg], linewidth=1.6, marker="o", markersize=4,
                    label=SHORT[cfg])
            top = max(top, p["rmv"].max(), p["rmse"].max())
        ax.plot([0, top * 1e3], [0, top * 1e3], color="#c2c2c2", linewidth=1.0, label="RMSE = RMV")
        _title(ax, f"binned RMSE vs predicted RMS σ (10 equal-count bins), {scope}")
        _label(ax, "root mean predicted variance (10⁻³ p.u.)", "RMSE (10⁻³ p.u.)")
        ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_condition_coverage(out, name):
    cond = pd.read_csv(Path(out) / "metrics" / "conditional_metrics.csv")
    cond = cond[(cond["scope"] == "all_predicted_buses") & cond["configuration"].isin([A, B])]
    order = {"load_level": ["low", "medium", "high"], "pv_level": ["zero", "low", "high"],
             "reverse_power_flow": ["no", "yes"], "voltage_level_min_vm": ["low", "medium", "high"],
             "measured_v_mean_feature": ["low", "medium", "high"],
             "time_of_day": ["00-06", "06-12", "12-18", "18-24"]}
    rows = [(c, b) for c, bins in order.items() for b in bins]
    n = cond[cond["configuration"] == A].set_index(["condition", "bin"])
    labels = [f"{c.replace('_', ' ')}: {b}  ({int(n.loc[(c, b), 'n_timesteps'])} steps, {int(n.loc[(c, b), 'n_days'])} d)"
              if (c, b) in n.index else f"{c.replace('_', ' ')}: {b}" for c, b in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = _fig(1, 3, 13.5, 6.0, sharey=True)
    for ax, metric, title, ref in ((axes[0, 0], "coverage_95", "95 % coverage", 0.95),
                                   (axes[0, 1], "z_rms", "RMS of standardized residual z", 1.0),
                                   (axes[0, 2], "mean_interval_width_95", "mean 95 % width (10⁻³ p.u.)", None)):
        for cfg, dy in ((A, 0.12), (B, -0.12)):
            values = []
            for c, b in rows:
                v = cond[(cond["configuration"] == cfg) & (cond["condition"] == c) & (cond["bin"] == b)][metric]
                values.append(float(v.iloc[0]) if len(v) else np.nan)
            values = np.asarray(values) * (1e3 if metric.startswith("mean_interval") else 1.0)
            ax.scatter(values, y + dy, color=COLORS[cfg], s=28, edgecolor=SURFACE, linewidth=1.5, label=SHORT[cfg],
                       zorder=3)
        if ref is not None:
            ax.axvline(ref, color=MUTED, linewidth=1.0)
        _title(ax, title)
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(labels, fontsize=7)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Test days, all 43 buses: performance by operating condition (ground-truth bins are retrospective)",
                 color=INK, fontsize=9)
    return _save(fig, out, name)


def fig_bus_metrics(out, name):
    bus = pd.read_csv(Path(out) / "metrics" / "bus_metrics.csv")
    base = bus[bus["configuration"] == A].copy()
    base["order"] = base["zero_injection_flag"].astype(int) * 0 + (~base["measured_flag"]).astype(int)
    base = base.sort_values(["order", "bus"])
    x = np.arange(len(base))
    labels = [bus_label(b, n) + (" *" if z else "") for b, n, z in
              zip(base["bus"], base["simbench_name"], base["zero_injection_flag"])]
    fig, axes = _fig(2, 1, 13.5, 6.4, sharex=True)
    ax = axes[0, 0]
    for cfg in (A, B, C):
        v = bus[bus["configuration"] == cfg].set_index("bus").loc[base["bus"], "coverage_95"]
        ax.scatter(x, v, color=COLORS[cfg], s=22, edgecolor=SURFACE, linewidth=1.2, label=SHORT[cfg], zorder=3)
    ax.axhline(0.95, color=MUTED, linewidth=1.0)
    n_meas = int(base["measured_flag"].sum())
    for a in axes[:, 0]:
        a.axvline(n_meas - 0.5, color="#c2c2c2", linewidth=1.0)
    _title(ax, f"95 % coverage per bus on the 61 test days (left of the rule: {n_meas} measured buses; * = zero-injection)")
    _label(ax, y="coverage")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    ax = axes[0, 0] if False else axes[1, 0]
    a_n = bus[bus["configuration"] == A].set_index("bus").loc[base["bus"], "nlpd"].to_numpy()
    for cfg, off in ((B, -0.2), (C, 0.2)):
        d = bus[bus["configuration"] == cfg].set_index("bus").loc[base["bus"], "nlpd"].to_numpy() - a_n
        ax.bar(x + off, d, width=0.38, color=COLORS[cfg], label=f"{SHORT[cfg]} − A")
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    _title(ax, "per-bus NLPD difference to A (negative = better)")
    _label(ax, y="Δ NLPD (nats)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    return _save(fig, out, name)


def fig_daily(out, name):
    daily = pd.read_csv(Path(out) / "metrics" / "daily_metrics.csv")
    daily = daily[(daily["dataset"] == "test") & (daily["scope"] == "all_predicted_buses")]
    piv = {m: daily.pivot(index="day_of_year", columns="configuration", values=m) for m in ("nlpd", "coverage_95", "z_rms")}
    days = piv["nlpd"].index.to_numpy()
    fig, axes = _fig(1, 2, 13.5, 3.9, gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0, 0]
    x = np.arange(len(days))
    d = (piv["nlpd"][B] - piv["nlpd"][A]).to_numpy()
    ax.bar(x, d, width=0.7, color=COLORS[B], label="B − A")
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    ax.set_xticks(x[::3])
    ax.set_xticklabels([str(v) for v in days[::3]], fontsize=6.5)
    _title(ax, f"daily NLPD difference B − A (negative = B better; {int((d < 0).sum())} of {len(d)} days)")
    _label(ax, "test day of year (chronological; Jan–Feb then Dec)", "Δ NLPD (nats)")
    ax = axes[0, 1]
    ax.scatter(piv["z_rms"][A], piv["z_rms"][B], color=COLORS[B], s=22, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    lim = [min(piv["z_rms"][A].min(), piv["z_rms"][B].min()) - 0.05, max(piv["z_rms"][A].max(), piv["z_rms"][B].max()) + 0.05]
    ax.plot(lim, lim, color="#c2c2c2", linewidth=1.0)
    ax.axhline(1, color=GRID, linewidth=0.8)
    ax.axvline(1, color=GRID, linewidth=0.8)
    _title(ax, "daily RMS z: A (x) vs B (y)")
    _label(ax, "RMS z, A", "RMS z, B")
    return _save(fig, out, name)


def fig_reliability(out, name):
    rel = pd.read_csv(Path(out) / "metrics" / "reliability.csv")
    pit = pd.read_csv(Path(out) / "metrics" / "pit_histogram.csv")
    fig, axes = _fig(1, 3, 13.5, 3.9)
    for ax, scope in ((axes[0, 0], "all_predicted_buses"), (axes[0, 1], "unmeasured")):
        r = rel[rel["scope"] == scope]
        for cfg in (A0, A, B, C):
            p = r[r["configuration"] == cfg]
            ax.plot(p["nominal"], p["observed"] - p["nominal"], color=COLORS[cfg], linewidth=1.6, marker="o",
                    markersize=3.5, label=SHORT[cfg])
        ax.axhline(0, color=MUTED, linewidth=1.0)
        _title(ax, f"reliability: observed − nominal central coverage ({scope})")
        _label(ax, "nominal level", "observed − nominal")
        ax.legend(fontsize=6.5, frameon=False)
    ax = axes[0, 2]
    p = pit[pit["scope"] == "all_predicted_buses"]
    for cfg in (A, B):
        q = p[p["configuration"] == cfg]
        ax.step(q["bin_low"], q["density"], where="post", color=COLORS[cfg], linewidth=1.6, label=SHORT[cfg])
    ax.axhline(1, color=MUTED, linewidth=1.0)
    _title(ax, "PIT histogram, all buses (flat = calibrated)")
    _label(ax, "PIT", "density")
    ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_standardized(pred, out, name):
    fig, axes = _fig(1, 2, 12, 3.8)
    grid = np.linspace(-6, 6, 301)
    bins = np.linspace(-6, 6, 97)
    for ax, mask, title in ((axes[0, 0], np.ones(len(pred), bool), "all 43 buses"),
                            (axes[0, 1], ~pred["measured_flag"].to_numpy(), "unmeasured buses")):
        for k, cfg in (("A", A), ("B", B), ("C", C)):
            z = (pred["e"] / pred[f"sd_{k}"]).to_numpy()[mask]
            ax.hist(np.clip(z, -6, 6), bins=bins, density=True, histtype="step", linewidth=1.6, color=COLORS[cfg],
                    label=f"{SHORT[cfg]} (RMS {np.sqrt(np.mean(z ** 2)):.3f}, kurt {stats.kurtosis(z):.2f})")
        ax.plot(grid, stats.norm.pdf(grid), color=MUTED, linewidth=1.0, label="N(0, 1)")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1)
        _title(ax, f"standardized test residuals z, {title} (log density)")
        _label(ax, "z = (y − μ) / σ", "density")
        ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_residual_variance(out, name):
    rv = pd.read_csv(Path(out) / "residual_variance" / "residual_variance_by_bus.csv")
    rv = rv[(rv["configuration"] == B) & (rv["dataset"] == "test")].copy()
    rv["order"] = (~rv["measured_flag"]).astype(int)
    rv = rv.sort_values(["order", "bus"])
    x = np.arange(len(rv))
    mult = pd.read_parquet(Path(out) / "predictions" / "test_predictions.parquet", columns=["w_A", "w_B"])
    mult_cal = pd.read_parquet(Path(out) / "predictions" / "variance_model_predictions.parquet", columns=["w_A", "w_B"])
    fig, axes = _fig(1, 2, 13.5, 4.2, gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0, 0]
    ax.vlines(x, rv["w_new_q05"] * 1e8, rv["w_new_q95"] * 1e8, color=COLORS[B], linewidth=2.0, label="B: 5–95 % range of w_i(x)")
    ax.scatter(x, rv["w_new_min"] * 1e8, color=COLORS[B], s=10, marker="_", label="B: min / max")
    ax.scatter(x, rv["w_new_max"] * 1e8, color=COLORS[B], s=10, marker="_")
    ax.scatter(x, rv["w_new_median"] * 1e8, color=COLORS[B], s=26, edgecolor=SURFACE, linewidth=1.2, zorder=3, label="B: median")
    ax.scatter(x, rv["w_original"] * 1e8, color=COLORS[A], s=26, marker="D", edgecolor=SURFACE, linewidth=1.2, zorder=4,
               label="A: original w_i")
    ax.set_xticks(x)
    ax.set_xticklabels([bus_label(b, n) + (" *" if z else "") for b, n, z in
                        zip(rv["bus"], rv["simbench_name"], rv["zero_injection_flag"])], rotation=90, fontsize=6.5)
    ax.axvline(int(rv["measured_flag"].sum()) - 0.5, color="#c2c2c2", linewidth=1.0)
    _title(ax, "residual variance per bus on the test days (left: measured buses; * = zero-injection)")
    _label(ax, y="residual variance (10⁻⁸ p.u.²)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax = axes[0, 1]
    bins = np.linspace(0.5, 2.2, 52)
    for frame, label, color in ((mult_cal, "variance-model days (fit data)", "#6a4ce2"), (mult, "test days", COLORS[B])):
        r = frame["w_B"] / frame["w_A"]
        ax.hist(r, bins=bins, density=True, histtype="step", linewidth=1.6, color=color, label=label)
    ax.axvline(1, color=MUTED, linewidth=1.0)
    _title(ax, "multiplier w_i(x) / w_i of B")
    _label(ax, "multiplier", "density")
    ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_feature_effect(out, name):
    out = Path(out)
    fit = json.load(open(out / "variance_model" / "fit_results.json", encoding="utf-8"))[B]
    coef = pd.read_csv(out / "variance_model" / "coefficients.csv")
    coef = coef[coef["configuration"] == B]
    feats = fit["spec"]["features"]
    fig, axes = _fig(1, 2, 12.5, 4.0)
    if len(feats) != 1:
        axes[0, 0].text(0.5, 0.5, "feature-effect plot drawn for single-feature models only", ha="center")
        return _save(fig, out, name)
    f = feats[0]
    centre, scale, lo, hi = fit["feature_center"][0], fit["feature_scale"][0], fit["feature_low"][0], fit["feature_high"][0]
    slopes = coef[f"slope_{f}"].to_numpy()
    cal_f = pd.read_parquet(out / "features" / "calibration_features.parquet")[f]
    test_f = pd.read_parquet(out / "features" / "test_features.parquet")[f]
    grid = np.linspace(min(cal_f.min(), test_f.min()), max(cal_f.max(), test_f.max()), 300)
    zc = (np.clip(grid, lo, hi) - centre) / scale
    ax = axes[0, 0]
    ax.plot(grid, np.exp(np.median(slopes) * zc), color=COLORS[B], linewidth=2.0, label="B: multiplier w_i(x) / w_i")
    ax.axhline(1, color=COLORS[A], linewidth=1.6, label="A: constant (multiplier 1)")
    ax.axvspan(grid.min(), lo, color=GRID, alpha=0.6, linewidth=0)
    ax.axvspan(hi, grid.max(), color=GRID, alpha=0.6, linewidth=0, label="outside variance-model range (clipped)")
    _title(ax, f"learned effect of {f} (shared slope {np.median(slopes):.3f} per SD)")
    _label(ax, f, "multiplier")
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[0, 1]
    for ds, label, color in (("variance_model", "variance-model days (fit data)", "#6a4ce2"), ("test", "test days (retrospective)", TRUTH)):
        p = pd.read_parquet(out / "predictions" / f"{'test' if ds == 'test' else 'variance_model'}_predictions.parquet")
        feat = (test_f if ds == "test" else cal_f).to_numpy()
        n_bus = p["bus"].nunique()
        z2a = ((p["y_true"] - p["mean"]) ** 2 / (p["v_latent"] + p["w_A"])).to_numpy().reshape(-1, n_bus).mean(axis=1)
        ratio = ((p["v_latent"] + p["w_B"]) / (p["v_latent"] + p["w_A"])).to_numpy().reshape(-1, n_bus).mean(axis=1)
        q = pd.qcut(feat, 10, labels=False, duplicates="drop")
        centres = pd.Series(feat).groupby(q).mean()
        ax.plot(centres, pd.Series(z2a).groupby(q).mean(), color=color, linewidth=1.4, marker="o", markersize=4,
                label=f"observed mean z_A², {label}")
        if ds == "test":
            ax.plot(centres, pd.Series(ratio).groupby(q).mean(), color=COLORS[B], linewidth=1.8, marker="s", markersize=4,
                    label="B: mean total-variance ratio (v_lat + w(x)) / (v_lat + w)")
    ax.axhline(1, color=MUTED, linewidth=1.0)
    _title(ax, f"empirical variance ratio by {f} decile vs the model's ratio")
    _label(ax, f, "ratio")
    ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_heatmap(pred, out, name):
    pred = pred.copy()
    pred["hour"] = pred["step_in_day"] // 4
    g = pred.groupby(["day_of_year", "hour"])
    ratio = (g["sd_B"].mean() / g["sd_A"].mean()).unstack()
    z2 = g.apply(lambda d: np.mean(d["e"] ** 2 / d["sd_A"] ** 2), include_groups=False).unstack()
    fig, axes = _fig(1, 2, 13.5, 6.0)
    for ax, data, title, label in ((axes[0, 0], ratio, "σ_B / σ_A (hourly mean over buses)", "ratio"),
                                   (axes[0, 1], z2, "observed mean z_A² (hourly, over buses)", "mean z_A²")):
        norm = TwoSlopeNorm(vmin=min(data.min().min(), 0.99), vcenter=1.0, vmax=max(data.max().max(), 1.01))
        if title.startswith("observed"):
            norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=4.0)
        im = ax.imshow(data.to_numpy(), aspect="auto", cmap=DIVERGING, norm=norm, interpolation="nearest")
        ax.set_yticks(np.arange(0, len(data), 4))
        ax.set_yticklabels([str(d) for d in data.index[::4]], fontsize=6.5)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)], fontsize=7)
        ax.grid(False)
        _title(ax, title)
        _label(ax, "hour of day", "test day of year")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label(label, color=MUTED, fontsize=7)
        cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle("Temporal structure on the test days (diverging scales centred at 1; values of z_A² above 4 saturate)",
                 color=INK, fontsize=9)
    return _save(fig, out, name)


def fig_selection(out, name):
    out = Path(out)
    a = pd.read_csv(out / "selection" / "stage_a_cv.csv")
    b = pd.read_csv(out / "selection" / "stage_b_cv.csv")
    lc = pd.read_csv(out / "variance_model" / "learning_curve.csv")
    fig, axes = _fig(1, 3, 13.5, 4.2)
    ax = axes[0, 0]
    lam = a["lam_int"].replace(np.inf, 10.0).replace(0.0, 1e-5)
    ax.errorbar(np.log10(lam), a["cv_nlpd"], yerr=a["diff_to_best_se"], color=COLORS[C], marker="o", markersize=4,
                linewidth=1.6, capsize=2)
    ax.set_xticks(np.log10(lam))
    ax.set_xticklabels(["0 (direct)" if v == 0 else ("∞ (w_i kept)" if np.isinf(v) else f"{v:g}") for v in a["lam_int"]],
                       rotation=45, fontsize=6.5)
    _title(ax, "stage A: constant models, LODO NLPD vs anchoring λ_int")
    _label(ax, "intercept penalty λ_int", "LODO mean NLPD")
    ax = axes[0, 1]
    b["fs"] = b["features"].map(lambda s: str(s).strip("[]").replace("'", "").replace(", ", "+"))
    best = b.groupby(["fs", "intercept_mode"])["cv_nlpd"].min().unstack()
    best = best.sort_values(best.columns[-1])
    y = np.arange(len(best))
    for mode, color, dy in (("direct", COLORS[C], 0.15), ("anchored_fixed_level", COLORS[B], -0.15)):
        if mode in best:
            ax.scatter(best[mode], y + dy, color=color, s=24, edgecolor=SURFACE, linewidth=1.2, zorder=3,
                       label={"direct": "direct intercept", "anchored_fixed_level": "level fixed at w_i"}[mode])
    ref = pd.read_csv(out / "selection" / "cv_per_day_original_gp.csv")["nlpd"].mean()
    ax.axvline(ref, color=COLORS[A], linewidth=1.4, label="A (original w_i)")
    ax.set_yticks(y)
    ax.set_yticklabels(best.index, fontsize=6.5)
    _title(ax, "stage B: best LODO NLPD per feature set")
    _label(ax, "LODO mean NLPD (lower = better)")
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[0, 2]
    m = lc.groupby(["model", "n_training_days"])["nlpd"].mean().unstack(0)
    colors = {"A_original": COLORS[A], "B": COLORS[B], "C_direct": COLORS[C]}
    labels = {"A_original": "A (no fit)", "B": "B structure", "C_direct": "C (constant refit)"}
    for model in m.columns:
        ax.plot(m.index, m[model], color=colors.get(model, MUTED), marker="o", markersize=4, linewidth=1.6,
                label=labels.get(model, model))
    ax.set_xticks(m.index)
    _title(ax, "learning curve within the 5 days (fit on k days, score the rest)")
    _label(ax, "number of variance-model days used for fitting", "mean NLPD of held-out days")
    ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, out, name)


def fig_scopes(out, name):
    pooled = pd.read_csv(Path(out) / "metrics" / "pooled_metrics.csv")
    pooled = pooled[pooled["dataset"] == "test"]
    scopes = ["all_predicted_buses", "measured", "unmeasured", "zero_injection", "zero_injection_measured",
              "zero_injection_unmeasured"]
    fig, axes = _fig(1, 3, 13.5, 3.6, sharey=True)
    y = np.arange(len(scopes))[::-1]
    for ax, metric, title, ref in ((axes[0, 0], "nlpd", "NLPD (nats)", None), (axes[0, 1], "coverage_95", "95 % coverage", 0.95),
                                   (axes[0, 2], "crps", "CRPS (10⁻⁴ p.u.)", None)):
        for cfg, dy in ((A0, 0.24), (A, 0.08), (B, -0.08), (C, -0.24)):
            p = pooled[pooled["configuration"] == cfg].set_index("scope").loc[scopes, metric].to_numpy()
            p = p * (1e4 if metric == "crps" else 1.0)
            ax.scatter(p, y + dy, color=COLORS[cfg], s=22, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=SHORT[cfg])
        if ref:
            ax.axvline(ref, color=MUTED, linewidth=1.0)
        _title(ax, title)
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([s.replace("_", " ") for s in scopes], fontsize=7)
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("Test days: evaluation scopes (zero-injection scopes contain 2–4 buses)", color=INK, fontsize=9)
    return _save(fig, out, name)


def make_figures(out):
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    pred, cond, feats = load(out)
    buses, days = representative_selection(pred, cond, out)
    made = []
    for k, (label, day) in enumerate(days):
        made.append(fig_daily_predictions(pred, buses, day, label, out, f"daily_predictions_{k + 1}_day{day}.png"))
    made.append(fig_decomposition(pred, buses, days[0][1], out, "uncertainty_decomposition.png"))
    made.append(fig_error_vs_sd(pred, buses, days[0][1], out, "errors_vs_uncertainty.png"))
    made.append(fig_condition_coverage(out, "coverage_by_operating_condition.png"))
    made.append(fig_bus_metrics(out, "bus_metrics.png"))
    made.append(fig_daily(out, "daily_metrics.png"))
    made.append(fig_reliability(out, "reliability.png"))
    made.append(fig_standardized(pred, out, "standardized_residuals.png"))
    made.append(fig_residual_variance(out, "residual_variance.png"))
    made.append(fig_feature_effect(out, "feature_effect.png"))
    made.append(fig_heatmap(pred, out, "temporal_heatmaps.png"))
    made.append(fig_selection(out, "model_selection.png"))
    made.append(fig_scopes(out, "evaluation_scopes.png"))
    with open(out / "figures" / "selection_rules.json", "w", encoding="utf-8") as file:
        json.dump({"buses": buses, "days": days,
                   "rules": {"buses": "measured non-ZI bus with median A-RMSE; unmeasured non-ZI bus with the largest "
                                      "A-RMSE; first measured ZI bus; first unmeasured ZI bus",
                             "days": "test day with the highest / lowest mean true total load; test day with the most "
                                     "reverse-power-flow steps"}}, file, indent=2)
    return made
