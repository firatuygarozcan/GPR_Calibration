"""Static figures of the two-stage experiment (read from the exported files only).

Colours: reference categorical slots 1-3 (validated all-pairs, light surface);
the report carries every plotted number as a table (contrast relief).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import MODEL_A, MODEL_B, MODEL_C, REPRESENTATIVE_DAY_RANK  # noqa: E402

COLORS = {MODEL_A: "#257de0", MODEL_B: "#f47230", MODEL_C: "#00b894"}
LABELS = {MODEL_A: "A: GP 30 d, GPR σ", MODEL_B: "B: GP1 15 d, GPR σ", MODEL_C: "C: GP1 15 d, GP2 σ"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SCOPE_TITLES = {"all_buses": "All 43 buses", "unmeasured": "30 unmeasured buses", "measured": "13 measured buses"}


def _log_axes(ax, x=True, y=True):
    """Log scale with ticks at 1, 2, 5 x 10^k only (labels like 2e-4), so tick labels do not collide."""
    fmt = ticker.FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-"))
    for on, axis, setter in ((x, ax.xaxis, ax.set_xscale), (y, ax.yaxis, ax.set_yscale)):
        if not on:
            continue
        setter("log")
        axis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(fmt)
        axis.set_minor_locator(ticker.LogLocator(base=10, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
        axis.set_minor_formatter(ticker.NullFormatter())


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "text.color": INK,
    })


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def _load(out):
    with open(out / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    npz = np.load(out / "predictions" / "test_predictions.npz")
    arrays = {k: npz[k] for k in npz.files}
    return frozen, arrays


def representative_days_from_files(out):
    stat = pd.read_csv(out / "metrics" / "test_day_load_statistic.csv", index_col=0).iloc[:, 0]
    stat = stat.sort_values(kind="mergesort")
    return {name: int(stat.index[rank]) for name, rank in REPRESENTATIVE_DAY_RANK.items()}


def reliability_figure(out):
    rel = pd.read_csv(out / "metrics" / "reliability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, scope in zip(axes, ("all_buses", "unmeasured", "measured")):
        ax.axhline(0, color=INK2, lw=0.8)
        for model in (MODEL_A, MODEL_B, MODEL_C):
            f = rel[(rel["model"] == model) & (rel["scope"] == scope)]
            ax.plot(100 * f["nominal"], 100 * (f["empirical"] - f["nominal"]), color=COLORS[model], marker="o",
                    ms=3.5, label=LABELS[model])
        ax.set_title(SCOPE_TITLES[scope])
        ax.set_xlabel("nominal central-interval level (%)")
    axes[0].set_ylabel("empirical − nominal coverage (pp)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Coverage error across nominal levels (test days)", x=0.01, ha="left", color=INK)
    _save(fig, out / "figures" / "reliability.png")


def calibration_curve_figure(out):
    cur = pd.read_csv(out / "metrics" / "calibration_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    for row, curve in enumerate(("pooled", "within_bus")):
        for col, scope in enumerate(("all_buses", "unmeasured", "measured")):
            ax = axes[row, col]
            f = cur[(cur["scope"] == scope) & (cur["curve"] == curve)]
            lo = min(f["rms_sigma"].min(), f["rmse"].min()) * 0.8
            hi = max(f["rms_sigma"].max(), f["rmse"].max()) * 1.25
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
            for model in (MODEL_A, MODEL_B, MODEL_C):
                g = f[f["model"] == model]
                ax.plot(g["rms_sigma"], g["rmse"], color=COLORS[model], marker="o", ms=4, label=LABELS[model])
            _log_axes(ax)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_title(f"{SCOPE_TITLES[scope]} — {'pooled σ deciles' if curve == 'pooled' else 'within-bus σ deciles'}")
            ax.set_xlabel("RMS predicted σ in bin (p.u.)")
            if col == 0:
                ax.set_ylabel("empirical RMSE in bin (p.u.)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Calibration curves: predicted RMS σ vs realized RMSE (10 equal-count bins; diagonal = calibrated)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "calibration_curves.png")


def bus_figure(out, frozen):
    bus = pd.read_csv(out / "metrics" / "bus_metrics.csv")
    order = frozen["bus_order"]
    measured = set(frozen["measured_buses"])
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    for ax, metric, ref, label in ((axes[0], "z_rms", 1.0, "RMS z"), (axes[1], "coverage_95", 0.95, "coverage of 95 % interval")):
        for k in x:
            if order[k] in measured:
                ax.axvspan(k - 0.5, k + 0.5, color="#f3f3f3", lw=0, zorder=0)
        ax.axhline(ref, color=INK2, lw=0.8)
        for offset, model in zip((-0.22, 0.0, 0.22), (MODEL_A, MODEL_B, MODEL_C)):
            f = bus[bus["model"] == model].set_index("bus").loc[order]
            ax.plot(x + offset, f[metric], ls="none", marker="o", ms=4, color=COLORS[model], label=LABELS[model])
        ax.set_ylabel(label)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(b) for b in order], fontsize=7)
    axes[1].set_xlabel("bus (pandapower index; grey background = measured bus)")
    axes[0].legend(loc="upper left", ncol=3)
    fig.suptitle("Per-bus calibration on the test days", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "bus_calibration.png")


def daily_figure(out):
    daily = pd.read_csv(out / "metrics" / "daily_metrics.csv")
    days = sorted(daily["day_of_year"].unique())
    pos = {d: i for i, d in enumerate(days)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    ax.axhline(1.0, color=INK2, lw=0.8)
    for model in (MODEL_A, MODEL_B, MODEL_C):
        f = daily[(daily["model"] == model) & (daily["scope"] == "all_buses")]
        ax.plot([pos[d] for d in f["day_of_year"]], f["z_rms"], color=COLORS[model], marker="o", ms=3,
                label=LABELS[model])
    ax.set_yscale("log")
    ax.set_xlabel("test day (chronological index in season order of day of year)")
    ax.set_ylabel("daily RMS z (all buses)")
    ax.legend(loc="center left")
    ax = axes[1]
    for model in (MODEL_A, MODEL_B, MODEL_C):
        f = daily[(daily["model"] == model) & (daily["scope"] == "all_buses")]
        ax.plot(f["rms_std"], f["rmse"], ls="none", marker="o", ms=4, color=COLORS[model], label=LABELS[model])
    lo = min(daily["rms_std"].min(), daily["rmse"].min()) * 0.9
    hi = max(daily["rms_std"].max(), daily["rmse"].max()) * 1.1
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
    _log_axes(ax)
    ax.set_xlabel("daily RMS predicted σ (p.u.)")
    ax.set_ylabel("daily RMSE (p.u.)")
    fig.suptitle("Daily calibration (61 test days, all buses)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "daily_calibration.png")


def temporal_figure(out, frozen):
    tem = pd.read_csv(out / "metrics" / "temporal_bus.csv")
    order = frozen["bus_order"]
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    for ax, metric, label in ((axes[0], "sigma_cv", "CV of σ over test timesteps"),
                              (axes[1], "spearman_sigma_abs_error", "Spearman ρ(σ_t, |e_t|)")):
        if metric == "spearman_sigma_abs_error":
            ax.axhline(0, color=INK2, lw=0.8)
        for offset, model in zip((-0.22, 0.0, 0.22), (MODEL_A, MODEL_B, MODEL_C)):
            f = tem[tem["model"] == model].set_index("bus").loc[order]
            ax.plot(x + offset, f[metric], ls="none", marker="o", ms=4, color=COLORS[model], label=LABELS[model])
        ax.set_ylabel(label)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(b) for b in order], fontsize=7)
    axes[1].set_xlabel("bus (pandapower index)")
    axes[0].legend(loc="upper left", ncol=3)
    fig.suptitle("Temporal variability of σ and its association with the realized error (within bus)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "temporal_variability.png")


def matched_figure(out):
    mp = pd.read_csv(out / "metrics" / "matched_pairs_pooled.csv")
    f = mp[(mp["scope"] == "all_buses") & (mp["subset"] == "all_pairs") & (mp["sigma_ratio_stratum"] != "overall")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    hi = 1.05 * np.nanmax(np.r_[f["predicted_sigma_ratio"], f["realized_rmse_ratio"]])
    ax.plot([1, hi], [1, hi], color=INK2, lw=0.8)
    for model in (MODEL_A, MODEL_B, MODEL_C):
        g = f[(f["model"] == model) & (f["n_pairs"] >= 100)]
        ax.plot(g["predicted_sigma_ratio"], g["realized_rmse_ratio"], color=COLORS[model], marker="o", ms=5,
                label=LABELS[model])
    ax.set_xlabel("predicted ratio  √(Σσ²_high / Σσ²_low)")
    ax.set_ylabel("realized ratio  √(Σe²_high / Σe²_low)")
    ax.set_title("Matched means: does a larger σ mean a larger error?")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.axhline(0.5, color=INK2, lw=0.8)
    strata = [s for s in f["sigma_ratio_stratum"].unique()]
    xs = np.arange(len(strata))
    for offset, model in zip((-0.2, 0.0, 0.2), (MODEL_A, MODEL_B, MODEL_C)):
        g = f[f["model"] == model].set_index("sigma_ratio_stratum").reindex(strata)
        ok = g["n_pairs"].fillna(0).to_numpy() >= 100
        ax.plot(xs[ok] + offset, g["concordance"].to_numpy()[ok], ls="none", marker="o", ms=5, color=COLORS[model],
                label=LABELS[model])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"σ ratio {s}" for s in strata], fontsize=7, rotation=15)
    ax.set_ylabel("P(|e_high| > |e_low|)")
    ax.set_title("Pairwise discrimination by σ-ratio stratum (≥100 pairs)")
    fig.suptitle("Matched-prediction analysis (same bus, |Δμ| ≤ 0.1 · development RMSE; all buses)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "matched_pairs.png")


def representative_figures(out, frozen, arrays, rep_days):
    order = list(frozen["bus_order"])
    buses = frozen["representative_buses"]
    days = arrays["day"]
    steps_h = arrays["step_in_day"] / 4.0
    names = []
    for day_name, day in rep_days.items():
        rows = days == day
        fig, axes = plt.subplots(len(buses), 2, figsize=(11, 2.7 * len(buses)), sharex=True)
        for r, (role, bus) in enumerate(buses.items()):
            j = order.index(int(bus))
            y = arrays["y_true"][rows, j]
            h = steps_h[rows]
            mu_a, mu = arrays["mean_A"][rows, j], arrays["mean_B_C"][rows, j]
            sd = {MODEL_A: np.sqrt(arrays["var_A"][rows, j]), MODEL_B: np.sqrt(arrays["var_B"][rows, j]),
                  MODEL_C: np.sqrt(arrays["var_C"][rows, j])}
            ax = axes[r, 0]
            ax.fill_between(h, mu - 1.96 * sd[MODEL_B], mu + 1.96 * sd[MODEL_B], color=COLORS[MODEL_B], alpha=0.18,
                            lw=0, label="B 95 % band")
            ax.fill_between(h, mu - 1.96 * sd[MODEL_C], mu + 1.96 * sd[MODEL_C], color=COLORS[MODEL_C], alpha=0.25,
                            lw=0, label="C 95 % band")
            ax.plot(h, mu_a, color=COLORS[MODEL_A], lw=1.0, label="A mean")
            ax.plot(h, mu, color=COLORS[MODEL_C], lw=1.2, label="B = C mean")
            ax.plot(h, y, color=INK, lw=1.2, label="truth")
            ax.set_ylabel(f"|V| bus {bus} (p.u.)")
            ax.set_title(f"{role.replace('_', ' ')}: bus {bus}", fontsize=9)
            ax = axes[r, 1]
            for model in (MODEL_A, MODEL_B, MODEL_C):
                ax.plot(h, sd[model], color=COLORS[model], label=f"σ {model}")
            ax.plot(h, np.abs(y - mu), ls="none", marker="o", ms=2.5, color=INK2, label="|error| B = C")
            ax.set_ylabel("p.u.")
        axes[0, 0].legend(loc="best", fontsize=7, ncol=2)
        axes[0, 1].legend(loc="best", fontsize=7, ncol=2)
        for ax in axes[-1]:
            ax.set_xlabel("hour of day")
        date = pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(day) - 1)
        fig.suptitle(f"Test day {date:%Y-%m-%d} (day {day}, {day_name.replace('_', ' ')} by summed measured P): "
                     "mean and 95 % bands (left), σ and |error| (right)", x=0.01, ha="left", color=INK)
        fig.tight_layout()
        name = f"representative_day_{day_name}.png"
        _save(fig, out / "figures" / name)
        names.append(name)
    return names


def development_figure(out):
    npz = np.load(out / "predictions" / "development_arrays.npz")
    z, m2 = npz["residual_days_z"], npz["residual_days_gp2_mean_in_sample"]
    m2_out = npz["gp1_days_gp2_mean"]
    noise = pd.read_csv(out / "models" / "per_output_noise.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    ax = axes[0]
    rel = z / z.mean(axis=0, keepdims=True)
    ax.hist(np.log10(np.maximum(rel.ravel(), 1e-8)), bins=80, color=COLORS[MODEL_C])
    ax.set_xlabel("log10(z / bus mean of z)  (residual days)")
    ax.set_ylabel("count")
    ax.set_title("Squared held-out residuals are heavy-tailed")
    ax = axes[1]
    order = np.argsort(m2.ravel())
    zr, mr = z.ravel()[order], m2.ravel()[order]
    bins = np.array_split(np.arange(len(order)), 20)
    ax.plot([np.mean(mr[b]) for b in bins], [np.mean(zr[b]) for b in bins], marker="o", ms=4, color=COLORS[MODEL_C])
    lo, hi = min(mr.min(), zr.min()), max(np.mean(mr[bins[-1]]), np.mean(zr[bins[-1]]))
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8)
    ax.set_xlabel("GP2 mean m2 (p.u.²), in sample")
    ax.set_ylabel("mean z in bin (p.u.²)")
    ax.set_title("GP2 fit on its own training days")
    ax = axes[2]
    g = noise[noise["gp"] == "gp2_residual"]
    ax.plot(np.arange(len(g)), g["noise_level"], ls="none", marker="o", ms=4, color=COLORS[MODEL_C])
    ax.set_yscale("log")
    ax.set_xlabel("output position (bus order)")
    ax.set_ylabel("GP2 White-Noise level (normalized)")
    ax.set_title("GP2 noise share per bus (1 = no signal)")
    fig.suptitle(f"Development diagnostics (no test data). GP2 mean on GP1 days: min {m2_out.min():.2e} p.u.²",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "development_gp2.png")


def make_figures(out, rep_days=None):
    _style()
    (out / "figures").mkdir(exist_ok=True)
    frozen, arrays = _load(out)
    rep_days = rep_days or representative_days_from_files(out)
    reliability_figure(out)
    calibration_curve_figure(out)
    bus_figure(out, frozen)
    daily_figure(out)
    temporal_figure(out, frozen)
    matched_figure(out)
    representative_figures(out, frozen, arrays, rep_days)
    development_figure(out)
