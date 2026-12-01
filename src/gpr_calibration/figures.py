"""Static diagnostic figures (PNG) built from the exported results of one season.

Colors: categorical slots 1-3 of the reference palette (blue, orange, aqua; the
first three slots validate all-pairs for colour-vision deficiency); the
correlation heatmap uses a blue <-> red diverging scale with a gray midpoint.
Every multi-series panel carries a legend, so identity never relies on colour.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

SERIES = {"raw": "#2a78d6", "calibrated": "#eb6834", "joint": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#1f1f1d", "#6b6a64", "#e4e3de", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#9c2a29"])
TITLES = {"vm_pu": "|V| model", "va_rel_degree": "θ_rel model"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _figure(ncols, width=10.0, height=3.8):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE, constrained_layout=True)
    for ax in np.atleast_1d(axes):
        _style(ax)
    return fig, np.atleast_1d(axes)


def standardized_residuals(out, predictions):
    test = predictions[(predictions["dataset"] == "test") & ~predictions["measured_flag"]]
    fig, axes = _figure(2)
    grid = np.linspace(-5, 5, 201)
    bins = np.linspace(-5, 5, 81)
    for ax, quantity in zip(axes, ("vm_pu", "va_rel_degree")):
        part = test[test["quantity"] == quantity]
        for key, column, label in (("raw", "z_raw", "raw σ"), ("calibrated", "z_cal", "calibrated σ")):
            z = part[column].to_numpy()
            ax.hist(np.clip(z, -5, 5), bins=bins, density=True, histtype="step", linewidth=2,
                    color=SERIES[key], label=f"{label} (RMS {np.sqrt(np.mean(z ** 2)):.3f})")
        ax.plot(grid, stats.norm.pdf(grid), color=MUTED, linewidth=1.2, linestyle="--", label="N(0, 1)")
        ax.set_title(f"{TITLES[quantity]}: standardized test residuals, unmeasured buses", color=INK, fontsize=9)
        ax.set_xlabel("z = (y − μ) / σ", color=MUTED, fontsize=8)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.savefig(out / "standardized_residuals.png", dpi=150)
    plt.close(fig)


def bus_coverage(out, bus_metrics):
    test = bus_metrics[(bus_metrics["dataset"] == "test") & (bus_metrics["model"] == "gp")]
    fig, axes = _figure(2, height=4.2)
    handles = {}
    for ax, quantity in zip(axes, ("vm_pu", "va_rel_degree")):
        part = test[test["quantity"] == quantity]
        selected = part[part["selected_calibration"]]["uncertainty"].iloc[0]
        for key, uncertainty, label in (("raw", "raw", "raw σ"), ("calibrated", selected, "calibrated σ")):
            rows = part[part["uncertainty"] == uncertainty].reset_index(drop=True)
            for m, role in (("o", "unmeasured bus"), ("s", "measured bus")):
                mask = rows["measured_flag"].to_numpy() == (m == "s")
                handles[f"{label}, {role}"] = ax.scatter(
                    np.flatnonzero(mask), rows.loc[mask, "coverage_95"], s=24, marker=m, color=SERIES[key],
                    edgecolor=SURFACE, linewidth=1.0)
        ax.axhline(0.95, color=MUTED, linewidth=1.2, linestyle="--")
        low = min(part["coverage_95"].min(), 0.95) - 0.002
        ax.set_ylim(low, 0.953)
        ax.text(ax.get_xlim()[1], 0.9505, "nominal 95 %", color=MUTED, fontsize=7, ha="right", va="bottom")
        ax.set_title(f"{TITLES[quantity]}: 95 % coverage per bus (test days)", color=INK, fontsize=9)
        ax.set_xlabel("bus position in the output order", color=MUTED, fontsize=8)
        ax.set_ylabel("coverage", color=MUTED, fontsize=8)
    fig.legend(list(handles.values()), list(handles.keys()), loc="outside lower center", ncol=4, frameon=False,
               fontsize=8, labelcolor=INK)
    fig.savefig(out / "bus_coverage.png", dpi=150)
    plt.close(fig)


def correlation(out, covariance_dir, manifest):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), facecolor=SURFACE, constrained_layout=True)
    measured = [row["measured"] for row in manifest["bus_order"]]
    for ax, quantity in zip(axes, ("vm_pu", "va_rel_degree")):
        C = pd.read_csv(covariance_dir / f"correlation_{quantity}.csv", index_col=0).to_numpy(float)
        image = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"{TITLES[quantity]}: residual correlation C (calibration days)", color=INK, fontsize=9)
        ticks = [i for i, m in enumerate(measured) if m]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["m"] * len(ticks), fontsize=6, color=MUTED)
        ax.set_yticks([])
        ax.set_xlabel("bus position (ticks: measured buses)", color=MUTED, fontsize=8)
    bar = fig.colorbar(image, ax=axes, shrink=0.8)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    bar.set_label("correlation", color=MUTED, fontsize=8)
    fig.savefig(out / "residual_correlation.png", dpi=150)
    plt.close(fig)


def chi2_pit(out, joint_steps):
    test = joint_steps[(joint_steps["dataset"] == "test") & (joint_steps["scope"] == "all_predicted_buses")]
    fig, axes = _figure(2)
    labels = {"raw_independent": ("raw", "raw σ, independent"),
              "calibrated_independent": ("calibrated", "calibrated σ, independent"),
              "calibrated_joint": ("joint", "calibrated σ, joint C")}
    grid = np.linspace(0, 1, 101)
    for ax, quantity in zip(axes, ("vm_pu", "va_rel_degree")):
        part = test[test["quantity"] == quantity]
        for model, (key, label) in labels.items():
            rows = part[part["uncertainty_model"] == model]
            pit = np.sort(stats.chi2.cdf(rows["mahalanobis2"].to_numpy(), rows["dimension"].iloc[0]))
            ecdf = np.searchsorted(pit, grid, side="right") / len(pit)
            ax.plot(grid, ecdf, color=SERIES[key], linewidth=2, label=label)
        ax.plot(grid, grid, color=MUTED, linewidth=1.2, linestyle="--", label="ideal (uniform)")
        ax.set_title(f"{TITLES[quantity]}: joint calibration, χ²₄₃ PIT of Mahalanobis distance (test)",
                     color=INK, fontsize=9)
        ax.set_xlabel("PIT value", color=MUTED, fontsize=8)
        ax.set_ylabel("empirical CDF", color=MUTED, fontsize=8)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="upper left")
    fig.savefig(out / "joint_chi2_pit.png", dpi=150)
    plt.close(fig)


def make_figures(season_dir):
    season_dir = Path(season_dir)
    out = season_dir / "figures"
    out.mkdir(exist_ok=True)
    with open(season_dir / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    predictions = pd.concat([
        pd.read_parquet(season_dir / "predictions" / "test_predictions.parquet"),
    ], ignore_index=True)
    standardized_residuals(out, predictions)
    bus_coverage(out, pd.read_csv(season_dir / "metrics" / "bus_metrics.csv"))
    correlation(out, season_dir / "covariance", manifest)
    chi2_pit(out, pd.read_parquet(season_dir / "metrics" / "joint_timestep_scores.parquet"))
    return sorted(p.name for p in out.glob("*.png"))
