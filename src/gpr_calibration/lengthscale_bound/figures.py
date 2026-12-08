"""Figures of the length-scale upper-bound experiment, built only from the exported files of ``winter/``.

Colors follow the validated categorical palette (slot 1 blue = B, slot 2 orange = L18); text stays in the ink
colors; every multi-series figure has a legend. Units: |V| in p.u., errors and standard deviations in 1e-4 p.u.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

from ..two_stage.config import DAILY_RMS_Z_BAND  # noqa: E402
from .config import MODEL_B, MODEL_L, NON_INFERIORITY_RMSE  # noqa: E402

COLORS = {MODEL_B: "#257de0", MODEL_L: "#f47230"}
LABELS = {MODEL_B: "B (ℓ ≈ 37.0, unconstrained)", MODEL_L: "L18 (ℓ ≤ 18)"}
SHORT = {MODEL_B: "B", MODEL_L: "L18"}
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f2f2f2"
SCALE = 1e4  # p.u. -> 1e-4 p.u.
DAY_SETS = {"calibration": "15 calibration days", "test": "61 test days"}
STRATA = ["[1, 1.1)", "[1.1, 1.25)", "[1.25, 1.5)", "[1.5, 2)", "[2, inf)"]
DPI = 200


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.titlelocation": "left", "axes.titleweight": "regular",
    })


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _metrics(out, day_set, name):
    return pd.read_csv(out / "metrics" / f"{day_set}_days" / f"{name}.csv")


def _arrays(out, day_set):
    with np.load(out / "inputs" / f"model_b_{day_set}.npz") as b, \
            np.load(out / "predictions" / f"l18_{day_set}.npz") as lz:
        b, lz = {k: b[k] for k in b.files}, {k: lz[k] for k in lz.files}
    if not np.array_equal(b["y"], lz["y"]):
        raise RuntimeError(f"{day_set}: B and L18 arrays have different targets.")
    return b, lz


def _shade_measured(ax, measured_positions):
    for x in measured_positions:
        ax.axvspan(x - 0.5, x + 0.5, color=SHADE, lw=0, zorder=0)


def _bus_axis(ax, buses):
    positions = np.arange(len(buses))
    ticks = positions[::3]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(buses[i]) for i in ticks])
    ax.set_xlim(-0.8, len(buses) - 0.2)
    ax.set_xlabel("bus (grey columns: measured buses)")
    ax.grid(axis="x", visible=False)


def _model_legend(fig_or_ax, extra=(), **kwargs):
    handles = [Line2D([], [], color=COLORS[m], marker="o", ms=5, lw=1.5, label=LABELS[m]) for m in (MODEL_B, MODEL_L)]
    fig_or_ax.legend(handles=handles + list(extra), **kwargs)


# ---------------------------------------------------------------------------
# Representative days
# ---------------------------------------------------------------------------


def representative_days(out, frozen):
    b, lz = _arrays(out, "test")
    bus_order = [int(v) for v in b["bus_order"]]
    days = frozen["representative_days"]
    buses = frozen["representative_buses"]
    bus_titles = {"unmeasured_largest_dev_rmse": "unmeasured, largest RMSE",
                  "unmeasured_smallest_dev_rmse": "unmeasured, smallest RMSE",
                  "measured_largest_dev_rmse": "measured, largest RMSE"}
    day_titles = {"min_load": "lowest", "median_load": "median", "max_load": "highest"}
    paths = []
    for key, day in days.items():
        rows = np.flatnonzero(b["day"] == day)
        hours = (b["step"][rows] % 96) * 0.25
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
        clipped_any = False
        for col, (bkey, bus) in enumerate(buses.items()):
            j = bus_order.index(int(bus))
            y = b["y"][rows, j]
            top, bottom = axes[0, col], axes[1, col]
            sds = {m: np.sqrt(arr["var"][rows, j]) for m, arr in ((MODEL_B, b), (MODEL_L, lz))}
            errs = {m: np.abs(y - arr["mu"][rows, j]) for m, arr in ((MODEL_B, b), (MODEL_L, lz))}
            cap = 1.15 * max(3.0 * max(v.max() for v in sds.values()),
                             max(np.percentile(v, 98) for v in errs.values())) * SCALE
            for model, arr in ((MODEL_B, b), (MODEL_L, lz)):
                mu, sd = arr["mu"][rows, j], sds[model]
                if model == MODEL_B:
                    top.fill_between(hours, mu - 1.96 * sd, mu + 1.96 * sd, color=COLORS[model], alpha=0.18, lw=0)
                else:
                    for sign in (-1, 1):
                        top.plot(hours, mu + sign * 1.96 * sd, color=COLORS[model], lw=0.8, ls=(0, (3, 2)))
                top.plot(hours, mu, color=COLORS[model], lw=1.5)
                bottom.plot(hours, sd * SCALE, color=COLORS[model], lw=2.0)
                e = errs[model] * SCALE
                inside = e <= cap
                bottom.plot(hours[inside], e[inside], ls="none", marker="o", ms=2.6, color=COLORS[model],
                            alpha=0.55, mec="none")
                clipped_any |= bool((~inside).any())
                for h, v in zip(hours[~inside], e[~inside]):
                    bottom.plot(h, cap * 0.985, marker="^", ms=5, color=COLORS[model], ls="none", clip_on=False)
                    bottom.annotate(f"{v:.0f}", xy=(h, cap * 0.985), xytext=(5 if model == MODEL_L else -5, -3),
                                    textcoords="offset points", fontsize=7, color=INK2,
                                    ha="left" if model == MODEL_L else "right")
            bottom.set_ylim(0, cap)
            top.plot(hours, y, color=INK, lw=1.1)
            top.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            top.ticklabel_format(axis="y", style="plain", useOffset=False)
            top.set_title(f"bus {bus} ({bus_titles.get(bkey, bkey)})")
            bottom.set_xlabel("hour of day")
            bottom.set_xticks([0, 6, 12, 18, 24])
        axes[0, 0].set_ylabel("|V| (p.u.)")
        axes[1, 0].set_ylabel("σ (lines) and |error| (dots)\n(1e-4 p.u.)")
        top_handles = [Line2D([], [], color=INK, lw=1.1, label="true |V|"),
                       Patch(facecolor=COLORS[MODEL_B], alpha=0.35, edgecolor="none",
                             label=f"{LABELS[MODEL_B]}: mean, ±1.96σ band"),
                       Line2D([], [], color=COLORS[MODEL_L], lw=1.5, label=f"{LABELS[MODEL_L]}: mean"),
                       Line2D([], [], color=COLORS[MODEL_L], lw=0.8, ls=(0, (3, 2)), label="L18 ±1.96σ")]
        bottom_handles = [Line2D([], [], color=COLORS[m], lw=2.0, label=f"{SHORT[m]} σ") for m in (MODEL_B, MODEL_L)] + [
            Line2D([], [], color=COLORS[m], ls="none", marker="o", ms=4, alpha=0.7, label=f"{SHORT[m]} |error|")
            for m in (MODEL_B, MODEL_L)]
        if clipped_any:
            bottom_handles.append(Line2D([], [], color=INK2, ls="none", marker="^", ms=5,
                                         label="|error| above the axis (value shown)"))
        fig.legend(handles=top_handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045))
        fig.legend(handles=bottom_handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.005))
        fig.suptitle(f"Test day {day} ({day_titles.get(key, key)} mean measured load of the 61 test days)",
                     x=0.01, ha="left", y=1.09, fontsize=11)
        fig.tight_layout()
        paths.append(_save(fig, out / "figures" / f"representative_day_{day}.png"))
    return paths


# ---------------------------------------------------------------------------
# Training diagnostics
# ---------------------------------------------------------------------------


def training_diagnostics(out, frozen):
    from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
    from .training import lml_terms

    per_bus = pd.read_csv(out / "models" / "per_bus_training.csv")
    b = per_bus[per_bus["model"] == MODEL_B].reset_index(drop=True)
    lt = per_bus[per_bus["model"] == MODEL_L].set_index("bus").loc[b["bus"]].reset_index()
    buses = b["bus"].astype(int).tolist()
    measured = [i for i, flag in enumerate(b["measured_flag"]) if flag]
    x = np.arange(len(buses))

    spectra = {}
    for model, info in ((MODEL_B, frozen["baseline"]["checkpoints"]["per_output"]),
                        (MODEL_L, frozen["checkpoints"]["per_output"])):
        gp = PerOutputNoiseDSSEGaussianProcess.load(out / info["file"])
        spectra[model] = (np.sort(lml_terms(gp)["eigenvalues"])[::-1], np.median(gp.noise_levels()))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    ax = axes[0, 0]
    _shade_measured(ax, measured)
    for model, frame in ((MODEL_B, b), (MODEL_L, lt)):
        ax.plot(x, frame["noise_variance_pu2"] * 1e8, color=COLORS[model], marker="o", ms=4, lw=1.0)
    ax.set_ylabel("White Noise variance w_i (1e-8 p.u.²)")
    ax.set_title("(a) per-bus White Noise variance")
    _bus_axis(ax, buses)
    _model_legend(ax, loc="upper left")

    ax = axes[0, 1]
    _shade_measured(ax, measured)
    for model, frame in ((MODEL_B, b), (MODEL_L, lt)):
        ax.plot(x, frame["effective_dof"], color=COLORS[model], marker="o", ms=4, lw=1.0)
    ax.set_ylabel("effective degrees of freedom\n(n = 1440 training rows)")
    ax.set_title("(b) per-bus effective degrees of freedom  tr(cR K_i⁻¹)")
    ax.set_ylim(bottom=0)
    _bus_axis(ax, buses)

    ax = axes[1, 0]
    _shade_measured(ax, measured)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.plot(x, lt["lml_data_fit"].to_numpy() - b["lml_data_fit"].to_numpy(), ls="none", marker="s", ms=4.5,
            color=INK2, label="Δ data fit")
    ax.plot(x, lt["lml_complexity"].to_numpy() - b["lml_complexity"].to_numpy(), ls="none", marker="^", ms=5,
            color=INK, mfc="white", label="Δ complexity term")
    ax.plot(x, lt["lml"].to_numpy() - b["lml"].to_numpy(), ls="none", marker="o", ms=4.5, color=INK, label="Δ LML")
    ax.set_ylabel("L18 − B (nats)")
    ax.set_title("(c) per-bus change of the training LML and its terms")
    _bus_axis(ax, buses)
    low = min((lt["lml_complexity"] - b["lml_complexity"]).min(), (lt["lml"] - b["lml"]).min())
    ax.set_ylim(low - 14, None)
    ax.legend(loc="lower left", ncol=3)

    ax = axes[1, 1]
    counts = []
    for model, (lam, w_med) in spectra.items():
        k = np.arange(1, lam.size + 1)
        ax.plot(k, lam, color=COLORS[model], lw=2.0)
        ax.axhline(w_med, color=COLORS[model], lw=1.0, ls="--")
        above = int((lam > w_med).sum())
        ax.plot(above, lam[above - 1], marker="o", ms=6, color=COLORS[model], mec=INK, mew=0.8)
        counts.append(f"{SHORT[model]}: {above} (median w_i = {w_med:.4f})")
    ax.text(0.02, 0.04, "eigenvalues above the median w_i\n" + "\n".join(counts), transform=ax.transAxes,
            color=INK, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-8, None)
    ax.set_xlabel("eigenvalue rank j")
    ax.set_ylabel("eigenvalue λ_j of c·R (normalized units)")
    ax.set_title("(d) eigenvalues of the training prior covariance c·R (dashed: median w_i)")
    _model_legend(ax, loc="upper right")
    fig.tight_layout()
    return _save(fig, out / "figures" / "training_diagnostics.png")


# ---------------------------------------------------------------------------
# Latent versus residual variance
# ---------------------------------------------------------------------------


def variance_components(out):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    labels, ypos = [], 0
    for day_set, title in DAY_SETS.items():
        pooled = _metrics(out, day_set, "variance_decomposition")
        for model in (MODEL_B, MODEL_L):
            row = pooled[(pooled["model"] == model) & (pooled["scope"] == "all_buses")].iloc[0]
            lat, noise = row["mean_latent_variance"] * 1e8, row["mean_noise_variance"] * 1e8
            ax.barh(ypos, noise, color=COLORS[model], alpha=0.35, height=0.62, edgecolor="white", lw=2)
            ax.barh(ypos, lat, left=noise, color=COLORS[model], height=0.62, edgecolor="white", lw=2)
            ax.text(noise + lat + 0.2, ypos, f"latent {100 * row['latent_share_of_mean_variance']:.1f} %",
                    va="center", color=INK, fontsize=8)
            labels.append(f"{SHORT[model]}, {title}")
            ypos += 1
        ypos += 0.4
    ax.set_yticks([0, 1, 2.4, 3.4])
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 19)
    ax.set_xlabel("mean predictive variance (1e-8 p.u.²), all 43 buses")
    ax.set_title("(a) White Noise (light) + latent (dark) variance")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    bus = _metrics(out, "test", "variance_decomposition_bus")
    b = bus[bus["model"] == MODEL_B].reset_index(drop=True)
    lt = bus[bus["model"] == MODEL_L].set_index("bus").loc[b["bus"]].reset_index()
    buses = b["bus"].astype(int).tolist()
    measured = [i for i, flag in enumerate(b["measured_flag"]) if flag]
    _shade_measured(ax, measured)
    x = np.arange(len(buses))
    for model, frame in ((MODEL_B, b), (MODEL_L, lt)):
        ax.plot(x, 100 * frame["latent_share_of_mean_variance"], color=COLORS[model], marker="o", ms=4, lw=1.0)
    ax.set_ylabel("latent share of mean σ² (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("(b) per-bus latent share, test days")
    _bus_axis(ax, buses)
    _model_legend(ax, loc="lower right", ncol=2)
    fig.tight_layout()
    return _save(fig, out / "figures" / "variance_components.png")


# ---------------------------------------------------------------------------
# Per-bus quantities on both day sets
# ---------------------------------------------------------------------------


def _per_bus_panel(ax, frame, column, scale=1.0, reference=None):
    b = frame[frame["model"] == MODEL_B].reset_index(drop=True)
    lt = frame[frame["model"] == MODEL_L].set_index("bus").loc[b["bus"]].reset_index()
    buses = b["bus"].astype(int).tolist()
    _shade_measured(ax, [i for i, flag in enumerate(b["measured_flag"]) if flag])
    if reference is not None:
        ax.axhline(reference, color=INK2, lw=0.9, ls="--")
    x = np.arange(len(buses))
    for model, data in ((MODEL_B, b), (MODEL_L, lt)):
        ax.plot(x, data[column] * scale, color=COLORS[model], marker="o", ms=3.8, lw=1.0)
    _bus_axis(ax, buses)


def temporal_uncertainty(out):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), sharey="col")
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        temporal = _metrics(out, day_set, "temporal_bus")
        _per_bus_panel(axes[row, 0], temporal, "sigma_cv", 100)
        axes[row, 0].set_ylabel("σ coefficient of variation (%)")
        axes[row, 0].set_title(f"temporal variability of σ, {title}")
        _per_bus_panel(axes[row, 1], temporal, "spearman_sigma_abs_error", reference=0)
        axes[row, 1].set_ylabel("Spearman(σ, |error|)")
        axes[row, 1].set_title(f"σ tracks |error|, {title}")
    axes[0, 0].set_ylim(bottom=0)
    fig.tight_layout()
    _model_legend(fig, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    return _save(fig, out / "figures" / "temporal_uncertainty.png")


def bus_calibration(out):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), sharey="col")
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        bus = _metrics(out, day_set, "bus_metrics")
        _per_bus_panel(axes[row, 0], bus, "z_rms", reference=1.0)
        axes[row, 0].set_ylabel("RMS z")
        axes[row, 0].set_title(f"per-bus RMS z (ideal 1), {title}")
        _per_bus_panel(axes[row, 1], bus, "coverage_95", 100, reference=95)
        axes[row, 1].set_ylabel("95 % interval coverage (%)")
        axes[row, 1].set_title(f"per-bus 95 % coverage, {title}")
    fig.tight_layout()
    _model_legend(fig, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    return _save(fig, out / "figures" / "bus_calibration.png")


# ---------------------------------------------------------------------------
# Daily calibration
# ---------------------------------------------------------------------------


def daily_calibration(out):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), gridspec_kw={"width_ratios": [1.7, 1]})
    low, high = DAILY_RMS_Z_BAND
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        daily = _metrics(out, day_set, "daily_metrics")
        daily = daily[daily["scope"] == "all_buses"]
        b = daily[daily["model"] == MODEL_B].sort_values("day_of_year").reset_index(drop=True)
        lt = daily[daily["model"] == MODEL_L].set_index("day_of_year").loc[b["day_of_year"]].reset_index()
        x = np.arange(len(b))
        ax = axes[row, 0]
        ax.axhspan(low, high, color=SHADE, lw=0, zorder=0)
        ax.axhline(1.0, color=INK2, lw=0.9, ls="--")
        for model, frame in ((MODEL_B, b), (MODEL_L, lt)):
            ax.plot(x, frame["z_rms"], color=COLORS[model], marker="o", ms=3.8, lw=1.0)
        step = 1 if len(b) <= 20 else 4
        ax.set_xticks(x[::step])
        ax.set_xticklabels(b["day_of_year"].astype(int).iloc[::step].astype(str))
        ax.set_xlabel("day of year (grey band: RMS z in [0.8, 1.25])")
        ax.set_ylabel("daily RMS z, all 43 buses")
        ax.set_title(f"daily RMS z, {title}")
        ax.grid(axis="x", visible=False)
        ax = axes[row, 1]
        xs = np.concatenate([b["rms_std"], lt["rms_std"]]) * SCALE
        ys = np.concatenate([b["rmse"], lt["rmse"]]) * SCALE
        xlim = (xs.min() - 0.15 * np.ptp(xs), xs.max() + 0.15 * np.ptp(xs))
        ylim = (ys.min() - 0.05 * np.ptp(ys), ys.max() + 0.05 * np.ptp(ys))
        ax.plot(xlim, xlim, color=INK2, lw=0.9, ls="--")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        for model, frame in ((MODEL_B, b), (MODEL_L, lt)):
            ax.plot(frame["rms_std"] * SCALE, frame["rmse"] * SCALE, ls="none", marker="o", ms=4.5,
                    color=COLORS[model], mec="white", mew=0.8)
        ax.set_xlabel("daily RMS σ (1e-4 p.u.)")
        ax.set_ylabel("daily RMSE (1e-4 p.u.)")
        ax.set_title(f"daily RMSE vs RMS σ (dashed: equal), {title}")
    _model_legend(axes[0, 0], loc="upper left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "daily_calibration.png")


# ---------------------------------------------------------------------------
# Calibration curves, reliability, matched pairs
# ---------------------------------------------------------------------------


def calibration_curves(out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
    curve_titles = {"pooled": "σ deciles pooled over buses", "within_bus": "σ deciles within each bus"}
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        curves = _metrics(out, day_set, "calibration_curves")
        curves = curves[curves["scope"] == "all_buses"]
        for col, curve in enumerate(("pooled", "within_bus")):
            ax = axes[row, col]
            sub = curves[curves["curve"] == curve]
            lo = min(sub["rms_sigma"].min(), sub["rmse"].min()) * SCALE * 0.95
            hi = max(sub["rms_sigma"].max(), sub["rmse"].max()) * SCALE * 1.03
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.9, ls="--")
            for model in (MODEL_B, MODEL_L):
                m = sub[sub["model"] == model].sort_values("bin")
                ax.plot(m["rms_sigma"] * SCALE, m["rmse"] * SCALE, color=COLORS[model], marker="o", ms=4.5, lw=1.5,
                        mec="white", mew=0.8)
            ax.set_xlabel("RMS σ in decile (1e-4 p.u.)")
            ax.set_ylabel("RMSE in decile (1e-4 p.u.)")
            ax.set_title(f"{curve_titles[curve]}, {title}")
    _model_legend(axes[0, 0], extra=[Line2D([], [], color=INK2, lw=0.9, ls="--", label="RMSE = RMS σ")],
                  loc="upper left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "calibration_curves.png")


def reliability(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (day_set, title) in zip(axes, DAY_SETS.items()):
        rel = _metrics(out, day_set, "reliability")
        rel = rel[rel["scope"] == "all_buses"]
        ax.axhline(0, color=INK2, lw=0.9, ls="--")
        for model in (MODEL_B, MODEL_L):
            m = rel[rel["model"] == model].sort_values("nominal")
            ax.plot(100 * m["nominal"], 100 * (m["empirical"] - m["nominal"]), color=COLORS[model], marker="o",
                    ms=3.8, lw=1.5)
        ax.set_xlabel("nominal central-interval coverage (%)")
        ax.set_title(f"coverage error, all 43 buses, {title}")
    axes[0].set_ylabel("empirical − nominal (percentage points)")
    _model_legend(axes[0], loc="lower left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "reliability.png")


def matched_pairs(out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    for col, (day_set, title) in enumerate(DAY_SETS.items()):
        pooled = _metrics(out, day_set, "matched_pairs_pooled")
        pooled = pooled[(pooled["scope"] == "all_buses") & (pooled["subset"] == "all_pairs")]
        ax = axes[0, col]
        ax.plot([1, 2.5], [1, 2.5], color=INK2, lw=0.9, ls="--")
        for model in (MODEL_B, MODEL_L):
            m = pooled[pooled["model"] == model].set_index("sigma_ratio_stratum")
            strata = m.loc[[s for s in STRATA if s in m.index]].dropna(subset=["predicted_sigma_ratio"])
            ax.plot(strata["predicted_sigma_ratio"], strata["realized_rmse_ratio"], color=COLORS[model], marker="o",
                    ms=5, lw=1.5, mec="white", mew=0.8)
            overall = m.loc["overall"]
            ax.plot(overall["predicted_sigma_ratio"], overall["realized_rmse_ratio"], marker="D", ms=7,
                    color=COLORS[model], mec=INK, mew=0.8, ls="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [1, 1.1, 1.25, 1.5, 2, 2.5]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
            axis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(0.98, 2.6)
        ax.set_ylim(0.85, 2.6)
        ax.set_xlabel("predicted uncertainty increase s (RMS σ_high / RMS σ_low)")
        ax.set_ylabel("realized RMSE increase r")
        ax.set_title(f"matched pairs by σ-ratio stratum, {title}")
        ax = axes[1, col]
        ax.axhline(0.5, color=INK2, lw=0.9, ls="--")
        width = 0.38
        for k, model in enumerate((MODEL_B, MODEL_L)):
            m = pooled[pooled["model"] == model].set_index("sigma_ratio_stratum")
            values = [m.loc[s, "concordance"] if s in m.index else np.nan for s in ["overall"] + STRATA]
            ax.bar(np.arange(6) + (k - 0.5) * width, values, width=width, color=COLORS[model], edgecolor="white",
                   lw=1.5)
            for i, v in enumerate(values):
                if not np.isfinite(v):
                    ax.text(i + (k - 0.5) * width, 0.41, "no\npairs", ha="center", va="bottom", fontsize=7,
                            color=INK2)
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(["all"] + [s.replace("inf", "∞") for s in STRATA])
        ax.set_xlabel("stratum of the pair's σ ratio")
        ax.set_ylabel("concordance P(|e_high| > |e_low|)")
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"concordance by stratum, {title}")
        ax.grid(axis="x", visible=False)
    _model_legend(axes[0, 0], extra=[
        Line2D([], [], color=INK2, marker="D", ms=6, mfc="white", ls="none", label="all pairs (overall)"),
        Line2D([], [], color=INK2, lw=0.9, ls="--", label="r = s")], loc="upper left")
    fig.tight_layout()
    return _save(fig, out / "figures" / "matched_pairs.png")


# ---------------------------------------------------------------------------
# Bootstrap differences (small multiples, one axis per metric)
# ---------------------------------------------------------------------------

DIFFERENCE_ROWS = [
    ("relative_rmse_change", "relative RMSE change L18/B − 1 (%)", 100),
    ("relative_mae_change", "relative MAE change (%)", 100),
    ("nlpd", "Δ NLPD (nats)", 1),
    ("crps", "Δ CRPS (1e-4 p.u.)", SCALE),
    ("abs_log_rms_z", "Δ |log RMS z|", 1),
    ("abs_coverage95_error", "Δ |coverage₉₅ − 0.95| (pp)", 100),
    ("mace", "Δ MACE (pp)", 100),
    ("bus_median_spearman_sigma_abs_error", "Δ bus-median Spearman(σ, |e|)", 1),
]


def bootstrap_differences(out):
    fig, axes = plt.subplots(len(DIFFERENCE_ROWS), 1, figsize=(7.5, 10.5))
    frames = {d: _metrics(out, d, "bootstrap_differences") for d in DAY_SETS}
    for ax, (metric, label, scale) in zip(axes, DIFFERENCE_ROWS):
        ax.axvline(0, color=INK2, lw=0.9)
        if metric == "relative_rmse_change":
            ax.axvline(100 * NON_INFERIORITY_RMSE, color=INK2, lw=0.9, ls="--")
            ax.text(100 * NON_INFERIORITY_RMSE, 1.55, " +2 % margin", color=INK2, fontsize=7.5, va="center")
        for k, (day_set, title) in enumerate(DAY_SETS.items()):
            row = frames[day_set]
            row = row[(row["scope"] == "all_buses") & (row["metric"] == metric)].iloc[0]
            y = 1 - k
            ax.plot([row["ci95_low"] * scale, row["ci95_high"] * scale], [y, y], color=INK, lw=1.5)
            ax.plot(row["difference"] * scale, y, marker="o" if k else "s", ms=6, color=INK, mfc="white" if not k else INK)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["calibration days", "test days"])
        ax.set_ylim(-0.6, 1.8)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle("L18 − B with day-block bootstrap 95 % intervals, all 43 buses\n"
                 "(positive is worse except for the Spearman row)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, out / "figures" / "bootstrap_differences.png")


# ---------------------------------------------------------------------------


def make_figures(out):
    _style()
    (out / "figures").mkdir(exist_ok=True)
    with open(out / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    paths = representative_days(out, frozen)
    paths += [training_diagnostics(out, frozen), variance_components(out), temporal_uncertainty(out),
              bus_calibration(out), daily_calibration(out), calibration_curves(out), reliability(out),
              matched_pairs(out), bootstrap_differences(out)]
    return paths
