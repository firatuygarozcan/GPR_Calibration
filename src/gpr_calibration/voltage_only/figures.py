"""Figures of the voltage-only normalization ablation, built only from the exported files of ``winter/``.

Colors: the validated categorical palette in fixed slot order (A blue, B orange, C aqua, D yellow, E magenta); text
stays in the ink colors; every multi-series figure has a legend and series are also marked by letter where the
form allows. Units: |V| in p.u., errors and standard deviations in 1e-4 p.u., variances in p.u.^2.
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

from .config import COMPARISONS, MODEL_A, MODEL_LABELS, MODELS  # noqa: E402

COLORS = dict(zip(MODELS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f2f2f2"
SCALE = 1e4  # p.u. -> 1e-4 p.u.
DAY_SETS = {"calibration": "15 calibration days (primary)", "test": "61 test days (exploratory)"}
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
    arrays = {}
    for model in MODELS:
        path = (out / "inputs" / f"model_a_{day_set}.npz" if model == MODEL_A
                else out / "predictions" / f"model_{model.lower()}_{day_set}.npz")
        with np.load(path) as data:
            arrays[model] = {k: data[k] for k in data.files}
    for model in MODELS:
        if not np.array_equal(arrays[model]["y"], arrays[MODEL_A]["y"]):
            raise RuntimeError(f"{day_set}: arrays of {model} have different targets.")
    return arrays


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


def _model_handles(models=MODELS, marker="o"):
    return [Line2D([], [], color=COLORS[m], marker=marker, ms=5, lw=1.5, label=MODEL_LABELS[m]) for m in models]


def _per_bus_panel(ax, frame, column, scale=1.0, reference=None, models=MODELS, log=False):
    first = frame[frame["model"] == models[0]].reset_index(drop=True)
    buses = first["bus"].astype(int).tolist()
    _shade_measured(ax, [i for i, flag in enumerate(first["measured_flag"]) if flag])
    if reference is not None:
        ax.axhline(reference, color=INK2, lw=0.9, ls="--")
    x = np.arange(len(buses))
    for model in models:
        data = frame[frame["model"] == model].set_index("bus").loc[buses]
        ax.plot(x, data[column] * scale, color=COLORS[model], marker="o", ms=3.2, lw=1.0)
    if log:
        ax.set_yscale("log")
    _bus_axis(ax, buses)


# ---------------------------------------------------------------------------
# Preprocessing (training rows only)
# ---------------------------------------------------------------------------


def preprocessing(out):
    v = pd.read_csv(out / "preprocessing" / "voltage_feature_diagnostics.csv")
    dist = pd.read_csv(out / "preprocessing" / "pairwise_distances.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.4, 1, 1.2]})
    ax = axes[0]
    x = np.arange(len(v))
    ax.bar(x - 0.2, v["sd_clean"] * SCALE, width=0.4, color="#257de0", edgecolor="white", lw=1.5,
           label="SD of the clean |V|")
    ax.bar(x + 0.2, v["sd_noise"] * SCALE, width=0.4, color="#c2c2c2", edgecolor="white", lw=1.5,
           label="SD of the measurement noise")
    for i, snr in enumerate(v["snr_variance_ratio"]):
        ax.text(i, max(v["sd_clean"].iloc[i], v["sd_noise"].iloc[i]) * SCALE + 0.6, f"{snr:.2f}", ha="center",
                fontsize=7, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(v["bus"].astype(str))
    ax.set_xlabel("measured bus (number above: SNR = var(clean) / var(noise))")
    ax.set_ylabel("SD over the 1440 training rows (1e-4 p.u.)")
    ax.set_ylim(0, v[["sd_clean", "sd_noise"]].to_numpy().max() * SCALE * 1.25)
    ax.set_title("(a) |V| inputs: signal versus measurement noise")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    ax.axhline(1.0, color=INK2, lw=0.9, ls="--")
    ax.plot(100 * v["noise_share_of_feature_variance"], v["standardization_upweighting"], ls="none", marker="o",
            ms=6, color=INK, mfc="white")
    offsets = {41: (5, -9), 42: (-13, 3), 25: (-14, -2), 27: (-2, -11), 31: (-9, 6), 22: (6, -5)}  # no overlaps
    for _, r in v.iterrows():
        ax.annotate(str(int(r["bus"])), (100 * r["noise_share_of_feature_variance"], r["standardization_upweighting"]),
                    xytext=offsets.get(int(r["bus"]), (4, 2)), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel("noise share of the feature's variance (%)")
    ax.set_ylabel("weight standardized / weight raw\n(= S_x² / s_d²)")
    ax.set_title("(b) standardization upweights noisy |V| inputs")

    ax = axes[2]
    spaces = [("V standardized (B, D)", "|V| standardized (B, D)"), ("V raw, internal units (C, E)", "|V| raw (C, E)"),
              ("P, Q, V standardized (A)", "P, Q, |V| standardized (A)")]
    ypos = 0
    labels = []
    for space, label in spaces:
        for data, marker in (("noisy", "o"), ("clean", "s")):
            r = dist[(dist["space"] == space) & (dist["data"] == data)].iloc[0]
            rms = r["rms"] if data == "noisy" else dist[(dist["space"] == space) & (dist["data"] == "noisy")].iloc[0]["rms"]
            ax.plot([r["p05"] / rms, r["p95"] / rms], [ypos, ypos], color=INK2, lw=1.5)
            ax.plot(r["median"] / rms, ypos, marker=marker, ms=6, color=INK, mfc="white" if data == "clean" else INK)
            ax.plot(r["nn_median"] / rms, ypos, marker="|", ms=10, mew=2, color="#ec4647")
            labels.append(f"{label}, {data}")
            ypos += 1
        ypos += 0.5
    ax.set_yticks([0, 1, 2.5, 3.5, 5, 6])
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_ylim(9.0, -0.6)  # inverted, with free space below the last row for the legend
    ax.set_xlabel("pairwise distance / RMS distance of the noisy inputs")
    ax.set_title("(c) pairwise distances of the training rows")
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1.5, label="5th–95th percentile"),
                       Line2D([], [], color=INK, marker="o", ls="none", label="median"),
                       Line2D([], [], color="#ec4647", marker="|", ms=10, mew=2, ls="none",
                              label="median nearest-neighbour distance")],
              loc="lower right", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, out / "figures" / "preprocessing_diagnostics.png")


# ---------------------------------------------------------------------------
# Hyperparameters and training LML
# ---------------------------------------------------------------------------


def hyperparameters(out):
    hyper = pd.read_csv(out / "models" / "hyperparameters.csv").set_index("model").loc[list(MODELS)]
    per_bus = pd.read_csv(out / "models" / "per_bus_training.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))

    ax = axes[0, 0]
    x = np.arange(len(MODELS))
    for k, (column, label, hatch) in enumerate((("length_scale_over_median_distance", "ℓ / median pairwise distance", None),
                                                ("length_scale_over_median_nn_distance", "ℓ / median nearest-neighbour distance", "//"))):
        values = hyper[column].to_numpy()
        ax.bar(x + (k - 0.5) * 0.38, values, width=0.38, color=[COLORS[m] for m in MODELS], edgecolor="white",
               lw=1.5, hatch=hatch, alpha=1.0 if k == 0 else 0.55)
        for i, val in enumerate(values):
            ax.text(x[i] + (k - 0.5) * 0.38, val, f"{val:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\nℓ = {hyper.loc[m, 'length_scale']:.3g}" for m in MODELS])
    ax.set_ylim(0, 1.3 * hyper["length_scale_over_median_nn_distance"].max())  # linear: bar lengths stay meaningful
    ax.set_ylabel("learned ℓ relative to input distances")
    ax.set_title("(a) length scale relative to the model's own input distances")
    ax.legend(handles=[Patch(facecolor=INK2, label="ℓ / median pairwise distance"),
                       Patch(facecolor=INK2, alpha=0.55, hatch="//", label="ℓ / median nearest-neighbour distance")],
              loc="upper right", fontsize=7.5)
    ax.grid(axis="x", visible=False)

    ax = axes[0, 1]
    ref = hyper.loc[MODEL_A, "log_marginal_likelihood_pu"]
    values = hyper["log_marginal_likelihood_pu"].to_numpy() - ref
    ax.axhline(0, color=INK2, lw=0.9)
    ax.bar(x, values, color=[COLORS[m] for m in MODELS], edgecolor="white", lw=1.5, width=0.6)
    for i, val in enumerate(values):
        ax.text(x[i], val, "reference" if val == 0 else f"{val:+,.0f}", ha="center", va="top", fontsize=7.5,
                color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("training LML in p.u. minus A's (nats)")
    ax.set_title(f"(b) training LML in physical units (A: {ref:,.0f} nats)")
    ax.grid(axis="x", visible=False)

    ax = axes[1, 0]
    _per_bus_panel(ax, per_bus, "signal_variance_pu2", 1e6, log=True)
    ax.set_ylabel("signal variance c_pu,i (1e-6 p.u.²)")
    ax.set_title("(c) per-bus signal variance in p.u.²")

    ax = axes[1, 1]
    _per_bus_panel(ax, per_bus, "noise_variance_pu2", 1e8, log=True)
    ax.set_ylabel("White Noise w_i,pu (1e-8 p.u.²)")
    ax.set_title("(d) per-bus White Noise in p.u.²")
    fig.legend(handles=_model_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, out / "figures" / "hyperparameters.png")


# ---------------------------------------------------------------------------
# Representative days
# ---------------------------------------------------------------------------

BUS_TITLES = {"unmeasured_largest_dev_rmse": "unmeasured, largest RMSE",
              "unmeasured_smallest_dev_rmse": "unmeasured, smallest RMSE",
              "measured_largest_dev_rmse": "measured, largest RMSE"}
DAY_TITLES = {"min_load": "lowest", "median_load": "median", "max_load": "highest"}


def representative_days(out, frozen):
    paths = []
    for day_set, key in (("calibration", "representative_calibration_days"), ("test", "representative_days")):
        arrays = _arrays(out, day_set)
        a = arrays[MODEL_A]
        bus_order = [int(v) for v in a["bus_order"]]
        n_days = len(np.unique(a["day"]))
        for dkey, day in frozen[key].items():
            rows = np.flatnonzero(a["day"] == day)
            hours = (a["step"][rows] % 96) * 0.25
            fig, axes = plt.subplots(len(MODELS) + 1, 3, figsize=(13, 14.5), sharex=True,
                                     gridspec_kw={"height_ratios": [1] * len(MODELS) + [1.15]})
            for col, (bkey, bus) in enumerate(frozen["representative_buses"].items()):
                j = bus_order.index(int(bus))
                y = a["y"][rows, j]
                lows, highs = [], []
                for row, model in enumerate(MODELS):
                    mu = arrays[model]["mu"][rows, j]
                    sd = np.sqrt(arrays[model]["var"][rows, j])
                    ax = axes[row, col]
                    ax.fill_between(hours, mu - 1.96 * sd, mu + 1.96 * sd, color=COLORS[model], alpha=0.22, lw=0)
                    ax.plot(hours, mu, color=COLORS[model], lw=1.4)
                    ax.plot(hours, y, color=INK, lw=1.0)
                    inside = float(np.mean(np.abs(y - mu) <= 1.96 * sd))
                    ax.text(0.99, 0.04, f"{model}: 95 % PI covers {100 * inside:.0f} %", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=7.5, color=INK)
                    lows.append(min((mu - 1.96 * sd).min(), y.min()))
                    highs.append(max((mu + 1.96 * sd).max(), y.max()))
                    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                    if col == 0:
                        ax.set_ylabel(f"{model}: |V| (p.u.)")
                pad = 0.04 * (max(highs) - min(lows))
                for row in range(len(MODELS)):
                    axes[row, col].set_ylim(min(lows) - pad, max(highs) + pad)
                axes[0, col].set_title(f"bus {bus} ({BUS_TITLES.get(bkey, bkey)})")
                ax = axes[-1, col]
                for model in MODELS:
                    ax.plot(hours, np.sqrt(arrays[model]["var"][rows, j]) * SCALE, color=COLORS[model], lw=1.6)
                ax.set_ylim(bottom=0)
                ax.set_xlabel("hour of day")
                ax.set_xticks([0, 6, 12, 18, 24])
                if col == 0:
                    ax.set_ylabel("predictive σ (1e-4 p.u.)")
            handles = [Line2D([], [], color=INK, lw=1.0, label="true |V|")] + [
                Patch(facecolor=COLORS[m], alpha=0.5, edgecolor="none", label=f"{MODEL_LABELS[m]}") for m in MODELS]
            fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035), fontsize=8)
            fig.suptitle(f"{day_set.capitalize()} day {day} ({DAY_TITLES.get(dkey, dkey)} mean measured load of the "
                         f"{n_days} {day_set} days): mean (line) and 95 % prediction interval (band); bottom row: σ",
                         x=0.01, ha="left", y=1.05, fontsize=10.5)
            fig.tight_layout()
            paths.append(_save(fig, out / "figures" / f"representative_{day_set}_day_{day}.png"))
    return paths


# ---------------------------------------------------------------------------
# Per-bus uncertainty, variance components, temporal variability
# ---------------------------------------------------------------------------


def per_bus_uncertainty(out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        ranking = _metrics(out, day_set, "ranking_bus")
        _per_bus_panel(axes[row, 0], ranking, "rms_sigma", SCALE)
        axes[row, 0].set_ylabel("RMS σ_i (1e-4 p.u.)")
        axes[row, 0].set_ylim(bottom=0)
        axes[row, 0].set_title(f"per-bus predictive SD, {title}")
        _per_bus_panel(axes[row, 1], ranking, "rms_sigma_over_rmse", reference=1.0)
        axes[row, 1].set_ylabel("RMS σ_i / RMSE_i")
        axes[row, 1].set_title(f"per-bus RMS σ relative to RMSE (ideal 1), {title}")
    fig.legend(handles=_model_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, out / "figures" / "per_bus_uncertainty.png")


def variance_components(out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    labels, ypos, ticks = [], 0, []
    for day_set, title in DAY_SETS.items():
        pooled = _metrics(out, day_set, "variance_decomposition")
        for model in MODELS:
            row = pooled[(pooled["model"] == model) & (pooled["scope"] == "all_buses")].iloc[0]
            lat, noise = row["mean_latent_variance"] * 1e8, row["mean_noise_variance"] * 1e8
            ax.barh(ypos, noise, color=COLORS[model], alpha=0.35, height=0.7, edgecolor="white", lw=2)
            ax.barh(ypos, lat, left=noise, color=COLORS[model], height=0.7, edgecolor="white", lw=2)
            ax.text(noise + lat, ypos, f"  {100 * row['latent_share_of_mean_variance']:.0f} %", va="center",
                    color=INK, fontsize=7.5)
            labels.append(f"{model}, {day_set}")
            ticks.append(ypos)
            ypos += 1
        ypos += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean predictive variance, all 43 buses (1e-8 p.u.²)")
    ax.set_title("(a) White Noise (light) + latent (dark); % = latent share")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)

    ax = axes[1]
    bus = _metrics(out, "calibration", "variance_decomposition_bus")
    _per_bus_panel(ax, bus, "latent_share_of_mean_variance", 100)
    ax.set_ylabel("latent share of mean σ² (%)")
    ax.set_ylim(0, 1.45 * 100 * bus["latent_share_of_mean_variance"].max())  # headroom for the legend
    ax.set_title("(b) per-bus latent share, calibration days")
    ax.legend(handles=_model_handles(), loc="upper center", fontsize=7.5, ncol=3)
    fig.tight_layout()
    return _save(fig, out / "figures" / "variance_components.png")


def temporal_uncertainty(out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), sharey="col")
    for row, (day_set, title) in enumerate(DAY_SETS.items()):
        temporal = _metrics(out, day_set, "temporal_bus")
        ranking = _metrics(out, day_set, "ranking_bus")
        _per_bus_panel(axes[row, 0], temporal, "sigma_cv", 100)
        axes[row, 0].set_ylabel("CV of σ_i(t) (%)")
        axes[row, 0].set_title(f"temporal variability of σ, {title}", fontsize=9)
        _per_bus_panel(axes[row, 1], temporal, "spearman_sigma_abs_error", reference=0)
        axes[row, 1].set_ylabel("Spearman(σ_i(t), |e_i(t)|)")
        axes[row, 1].set_title(f"σ tracks |error| over time, {title}", fontsize=9)
        _per_bus_panel(axes[row, 2], ranking, "temporal_c", reference=0.5)
        axes[row, 2].set_ylabel("temporal C (pairwise ranking accuracy)")
        axes[row, 2].set_title(f"pairwise ranking accuracy, {title}", fontsize=9)
    axes[0, 0].set_ylim(bottom=0)
    fig.legend(handles=_model_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, out / "figures" / "temporal_uncertainty.png")


LABEL_OFFSETS = {"A": (6, 3), "B": (-14, 4), "C": (6, 4), "D": (-14, -12), "E": (6, -12)}  # B–E nearly coincide


def discrimination_vs_magnitude(out):
    """One point per model and day set: magnitude (x) versus scale-free discrimination (y)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [("rms_predictive_sd", "RMS σ, all buses (1e-4 p.u.)", SCALE, "variance_decomposition"),
             ("median_sigma_cv", "bus-median CV of σ_i(t) (%)", 100, "temporal_summary"),
             ("rms_sigma_ratio_unmeasured_over_measured", "RMS σ unmeasured / measured", 1, "measured_vs_unmeasured")]
    for ax, (column, label, scale, table) in zip(axes, specs):
        for day_set, filled in (("calibration", True), ("test", False)):
            rank = _metrics(out, day_set, "ranking_summary")
            rank = rank[rank["scope"] == "all_buses"].set_index("model")
            frame = _metrics(out, day_set, table)
            if "scope" in frame.columns:
                frame = frame[frame["scope"] == "all_buses"]
            frame = frame.set_index("model")
            for model in MODELS:
                xv = frame.loc[model, column] * scale
                yv = rank.loc[model, "bus_median_temporal_c"] if table != "measured_vs_unmeasured" else None
                if table == "measured_vs_unmeasured":
                    yv = frame.loc[model, "rmse_ratio_unmeasured_over_measured"]
                ax.plot(xv, yv, marker="o" if filled else "s", ms=8, color=COLORS[model],
                        mfc=COLORS[model] if filled else "white", mew=1.6, ls="none")
                ax.annotate(model, (xv, yv), xytext=LABEL_OFFSETS[model], textcoords="offset points", fontsize=8,
                            color=INK)
        ax.set_xlabel(label)
        if table == "measured_vs_unmeasured":
            lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lims, lims, color=INK2, lw=0.9, ls="--")
            ax.set_ylabel("RMSE unmeasured / measured")
            ax.set_title("(c) spatial: σ ratio vs error ratio (dashed: equal)")
        else:
            ax.axhline(0.5, color=INK2, lw=0.9, ls="--")
            ax.set_ylabel("bus-median temporal C (0.5 = no discrimination)")
            ax.set_title("(a) discrimination vs σ magnitude" if column == "rms_predictive_sd"
                         else "(b) discrimination vs σ variability")
    handles = _model_handles(marker="o") + [
        Line2D([], [], color=INK2, marker="o", ls="none", ms=7, label="calibration days (filled)"),
        Line2D([], [], color=INK2, marker="s", mfc="white", ls="none", ms=7, label="test days (open)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1), fontsize=8)
    fig.tight_layout()
    return _save(fig, out / "figures" / "discrimination_vs_magnitude.png")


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
            for model in MODELS:
                m = sub[sub["model"] == model].sort_values("bin")
                ax.plot(m["rms_sigma"] * SCALE, m["rmse"] * SCALE, color=COLORS[model], marker="o", ms=4, lw=1.4,
                        mec="white", mew=0.8)
            ax.set_xlabel("RMS σ in decile (1e-4 p.u.)")
            ax.set_ylabel("RMSE in decile (1e-4 p.u.)")
            ax.set_title(f"{curve_titles[curve]},\n{title}", fontsize=9)
    fig.legend(handles=_model_handles() + [Line2D([], [], color=INK2, lw=0.9, ls="--", label="RMSE = RMS σ")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    return _save(fig, out / "figures" / "calibration_curves.png")


def reliability(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, (day_set, title) in zip(axes, DAY_SETS.items()):
        rel = _metrics(out, day_set, "reliability")
        rel = rel[rel["scope"] == "all_buses"]
        ax.axhline(0, color=INK2, lw=0.9, ls="--")
        for model in MODELS:
            m = rel[rel["model"] == model].sort_values("nominal")
            ax.plot(100 * m["nominal"], 100 * (m["empirical"] - m["nominal"]), color=COLORS[model], marker="o",
                    ms=3.2, lw=1.4)
        ax.set_xlabel("nominal central-interval coverage (%)")
        ax.set_title(f"coverage error, all 43 buses, {title}", fontsize=9)
    axes[0].set_ylabel("empirical − nominal (percentage points)")
    fig.legend(handles=_model_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    return _save(fig, out / "figures" / "reliability.png")


def matched_pairs(out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for col, (day_set, title) in enumerate(DAY_SETS.items()):
        pooled = _metrics(out, day_set, "matched_pairs_pooled")
        pooled = pooled[(pooled["scope"] == "all_buses") & (pooled["subset"] == "all_pairs")]
        ax = axes[0, col]
        top = 1.15 * pooled.loc[pooled["n_pairs"] > 0, "realized_rmse_ratio"].max()
        ax.plot([1, 2.5], [1, 2.5], color=INK2, lw=0.9, ls="--")
        for model in MODELS:
            m = pooled[pooled["model"] == model].set_index("sigma_ratio_stratum")
            strata = m.loc[[s for s in STRATA if s in m.index]].dropna(subset=["predicted_sigma_ratio"])
            strata = strata[strata["n_pairs"] > 0]
            ax.plot(strata["predicted_sigma_ratio"], strata["realized_rmse_ratio"], color=COLORS[model], marker="o",
                    ms=4.5, lw=1.3, mec="white", mew=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [1, 1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
            axis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(0.98, 2.8)
        ax.set_ylim(0.85, max(2.8, top))  # every stratum with pairs stays inside the axes
        ax.set_xlabel("predicted uncertainty increase s (RMS σ_high / RMS σ_low)")
        ax.set_ylabel("realized RMSE increase r")
        ax.set_title(f"matched pairs by σ-ratio stratum, {title}", fontsize=9)
        ax = axes[1, col]
        ax.axhline(0.5, color=INK2, lw=0.9, ls="--")
        width = 0.16
        for k, model in enumerate(MODELS):
            m = pooled[pooled["model"] == model].set_index("sigma_ratio_stratum")
            keys = ["overall"] + STRATA
            counts = [m.loc[s, "n_pairs"] if s in m.index else 0 for s in keys]
            values = [m.loc[s, "concordance"] if n > 0 else np.nan for s, n in zip(keys, counts)]
            pos = np.arange(6) + (k - 2) * width
            bars = ax.bar(pos, values, width=width, color=COLORS[model], edgecolor="white", lw=1.0)
            for bar, n in zip(bars, counts):
                if 0 < n < 1000:
                    bar.set_alpha(0.35)  # too few pairs for a stable concordance
            for i, n in enumerate(counts):
                if n == 0:
                    ax.text(pos[i], 0.405, "–", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(["all"] + [s.replace("inf", "∞") for s in STRATA])
        ax.set_xlim(-0.55, 5.55)
        ax.set_xlabel("stratum of the pair's σ ratio (–: no pairs; pale: fewer than 1000 pairs)")
        ax.set_ylabel("concordance P(|e_high| > |e_low|)")
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"concordance by stratum, {title}", fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=_model_handles() + [Line2D([], [], color=INK2, lw=0.9, ls="--", label="r = s / chance")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, out / "figures" / "matched_pairs.png")


# ---------------------------------------------------------------------------
# Bootstrap differences (small multiples, one axis per metric)
# ---------------------------------------------------------------------------

DIFFERENCE_ROWS = [
    ("relative_rmse_change", "relative RMSE change (%)", 100),
    ("nlpd", "Δ NLPD (nats)", 1),
    ("crps", "Δ CRPS (1e-4 p.u.)", SCALE),
    ("abs_log_rms_z", "Δ |log RMS z|", 1),
    ("abs_coverage95_error", "Δ |coverage₉₅ − 0.95| (pp)", 100),
    ("bus_median_spearman_sigma_abs_error", "Δ bus-median Spearman(σ, |e|)", 1),
]


def bootstrap_differences(out):
    """B − A on its own axis: its effects are 10-100 times larger and would hide the normalization comparisons."""
    fig = plt.figure(figsize=(15, 9.4))
    grid = fig.add_gridspec(4, 3, height_ratios=[1.0, 3.0, 1.0, 3.0])
    frames = {d: _metrics(out, d, "bootstrap_differences") for d in DAY_SETS}
    names = [f"{left}-{right}" for left, right in COMPARISONS]
    groups = (names[:1], names[1:])

    def draw(ax, comps, metric, scale):
        ax.axvline(0, color=INK2, lw=0.9)
        for i, comp in enumerate(comps):
            for k, day_set in enumerate(DAY_SETS):
                f = frames[day_set]
                r = f[(f["scope"] == "all_buses") & (f["metric"] == metric) & (f["comparison"] == comp)].iloc[0]
                yv = i + (0.18 if k else -0.18)
                ax.plot([r["ci95_low"] * scale, r["ci95_high"] * scale], [yv, yv], color=INK if not k else INK2,
                        lw=1.5)
                ax.plot(r["difference"] * scale, yv, marker="o" if not k else "s", ms=5.5, color=INK,
                        mfc=INK if not k else "white")
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels([n.replace("-", " − ") for n in comps])
        ax.set_ylim(len(comps) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)

    for j, (metric, label, scale) in enumerate(DIFFERENCE_ROWS):
        block, col = divmod(j, 3)
        top = fig.add_subplot(grid[2 * block, col])
        draw(top, groups[0], metric, scale)
        top.set_title(label, fontsize=9)
        bottom = fig.add_subplot(grid[2 * block + 1, col])
        draw(bottom, groups[1], metric, scale)
    fig.legend(handles=[Line2D([], [], color=INK, marker="o", lw=1.5, label="calibration days (primary)"),
                        Line2D([], [], color=INK2, marker="s", mfc="white", lw=1.5, label="test days (exploratory)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Differences left − right with day-block bootstrap 95 % intervals, all 43 buses (negative is better "
                 "except for the Spearman panels). B − A has its own x axis above the four normalization comparisons.",
                 x=0.01, ha="left", y=1.08, fontsize=10)
    fig.tight_layout()
    return _save(fig, out / "figures" / "bootstrap_differences.png")


# ---------------------------------------------------------------------------


def make_figures(out):
    _style()
    (out / "figures").mkdir(exist_ok=True)
    with open(out / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    paths = [preprocessing(out), hyperparameters(out)]
    paths += representative_days(out, frozen)
    paths += [per_bus_uncertainty(out), variance_components(out), temporal_uncertainty(out),
              discrimination_vs_magnitude(out), calibration_curves(out), reliability(out), matched_pairs(out),
              bootstrap_differences(out)]
    return paths
