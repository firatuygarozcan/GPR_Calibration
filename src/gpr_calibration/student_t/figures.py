"""Figures of the post-hoc Student-t experiment (read from the exported files only).

Colours: reference categorical slots 1-3 (validated all-pairs on the light surface);
every plotted number is also tabulated in the report.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import COVERAGE_LEVELS, MODEL_LABELS, MODELS, REPRESENTATIVE_BUSES, REPRESENTATIVE_DAYS  # noqa: E402
from .distributions import build_models  # noqa: E402

COLORS = {"G": "#257de0", "G_c": "#f47230", "T": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SCOPE_TITLES = {"all_buses": "All 43 buses", "unmeasured": "30 unmeasured buses", "measured": "13 measured buses"}


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5,
        "savefig.dpi": 160,
    })


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _models(out):
    with open(out / "frozen_parameters.json", encoding="utf-8") as file:
        p = json.load(file)["parameters"]
    return build_models(p["G_c"]["c"], p["T"]["nu"], p["T"]["k"])


def _arrays(out, name):
    with np.load(out / "inputs" / f"model_b_{name}.npz") as npz:
        return {k: npz[k] for k in npz.files}


def reliability_figure(out):
    rel = pd.read_csv(out / "metrics" / "test_reliability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, scope in zip(axes, SCOPE_TITLES):
        f = rel[rel["scope"] == scope]
        ax.axhline(0, color=INK2, lw=0.8)
        for model in MODELS:
            g = f[f["model"] == model]
            ax.plot(g["nominal"], 100 * g["error"], marker="o", ms=3, color=COLORS[model], label=MODEL_LABELS[model])
        for lv in COVERAGE_LEVELS:
            ax.axvline(lv, color=GRID, lw=1.2, zorder=0)
        ax.set_title(SCOPE_TITLES[scope])
        ax.set_xlabel("nominal central coverage")
    axes[0].set_ylabel("observed − nominal coverage (percentage points)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Reliability on the 61 test days (central intervals; 0 = calibrated)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "reliability.png")


def pit_figure(out):
    pit = pd.read_csv(out / "metrics" / "test_pit.csv")
    bins = [c for c in pit.columns if c.startswith("bin_")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, model in zip(axes, MODELS):
        f = pit[(pit["model"] == model) & (pit["scope"] == "all_buses")].iloc[0]
        freq = f[bins].to_numpy(float)
        x = (np.arange(len(bins)) + 0.5) / len(bins)
        ax.bar(x, freq * len(bins), width=0.9 / len(bins), color=COLORS[model])
        ax.axhline(1.0, color=INK2, lw=0.8)
        ax.set_title(f"{MODEL_LABELS[model]} (mean |dev| {f['mean_abs_dev_from_uniform']:.4f})")
        ax.set_xlabel("PIT")
    axes[0].set_ylabel("density (1 = uniform)")
    fig.suptitle("PIT histograms, test days, all buses", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "pit.png")


def tails_figure(out):
    models = _models(out)
    test, cal = _arrays(out, "test"), _arrays(out, "calibration")
    z = ((test["y"] - test["mu"]) / np.sqrt(test["var"])).ravel()
    zc = ((cal["y"] - cal["mu"]) / np.sqrt(cal["var"])).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    edges = np.linspace(-8, 8, 161)
    centers = 0.5 * (edges[1:] + edges[:-1])
    dens = np.histogram(z, bins=edges, density=True)[0]
    keep = dens > 0
    ax.plot(centers[keep], dens[keep], ls="none", marker="o", ms=2.5, color=INK, label="test days, observed")
    grid = np.linspace(-8, 8, 801)
    for name, m in models.items():
        ax.plot(grid, m.density_z(grid), color=COLORS[name], label=MODEL_LABELS[name])
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("z = (y − μ) / σ")
    ax.set_ylabel("density (log scale)")
    ax.set_title("Standardized residuals and predictive densities")
    ax.legend(loc="upper left")
    ax = axes[1]
    q = np.linspace(0, 7, 141)
    obs = np.array([(np.abs(z) > v).mean() for v in q])
    obs_c = np.array([(np.abs(zc) > v).mean() for v in q])
    ax.plot(q, np.where(obs > 0, obs, np.nan), color=INK, label="test days, observed")
    ax.plot(q, np.where(obs_c > 0, obs_c, np.nan), color=INK2, ls="--", label="calibration days, observed")
    for name, m in models.items():
        ax.plot(q, [m.exceedance(v) for v in q], color=COLORS[name], label=MODEL_LABELS[name])
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1.2)
    ax.set_xlabel("q")
    ax.set_ylabel("P(|z| > q)")
    ax.set_title("Two-sided exceedance")
    ax.legend(loc="lower left")
    fig.suptitle("Tails of the standardized residuals (all 43 buses)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "tails.png")


def bus_figure(out):
    bus = pd.read_csv(out / "metrics" / "test_bus.csv")
    order = sorted(bus["bus"].unique())
    x = np.arange(len(order))
    measured = bus.drop_duplicates("bus").set_index("bus").loc[order, "measured"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    pv = {m: bus.pivot(index="bus", columns="model", values=m).loc[order] for m in ("nlpd", "mace")}
    for ax in axes:
        for i in np.where(measured)[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="#f3f3f3", zorder=0)
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=0.8)
    for model, off in (("G_c", -0.15), ("T", 0.15)):
        ax.plot(x + off, pv["nlpd"][model] - pv["nlpd"]["G"], ls="none", marker="o", ms=4, color=COLORS[model],
                label=f"{MODEL_LABELS[model]} − G")
    ax.set_ylabel("NLPD difference to G (nats)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax = axes[1]
    for model, off in zip(MODELS, (-0.2, 0.0, 0.2)):
        ax.plot(x + off, pv["mace"][model], ls="none", marker="o", ms=4, color=COLORS[model], label=MODEL_LABELS[model])
    ax.set_ylabel("MACE (50/80/90/95/99 %)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in order], fontsize=7)
    ax.set_xlabel("bus (pandapower index; grey background = measured bus)")
    fig.suptitle("Per-bus results on the test days", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "bus_calibration.png")


def daily_figure(out):
    daily = pd.read_csv(out / "metrics" / "test_daily.csv")
    days = sorted(daily["day_of_year"].unique(), key=lambda d: (d < 182, d))  # Dec first, then Jan-Feb
    x = np.arange(len(days))
    pv = {m: daily.pivot(index="day_of_year", columns="model", values=m).loc[days]
          for m in ("nlpd", "coverage_50", "coverage_99")}
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=0.8)
    for model in ("G_c", "T"):
        ax.plot(x, pv["nlpd"][model] - pv["nlpd"]["G"], marker="o", ms=3, color=COLORS[model],
                label=f"{MODEL_LABELS[model]} − G")
    ax.set_ylabel("daily NLPD − G (nats)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    for ax, key, level in ((axes[1], "coverage_50", 0.5), (axes[2], "coverage_99", 0.99)):
        ax.axhline(level, color=INK2, lw=0.8)
        for model in MODELS:
            ax.plot(x, pv[key][model], marker="o", ms=3, color=COLORS[model], label=MODEL_LABELS[model])
        ax.set_ylabel(f"daily coverage {int(level * 100)} %")
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    axes[2].set_xticks(x[::3])
    axes[2].set_xticklabels([str(d) for d in days][::3], fontsize=7)
    axes[2].set_xlabel("test day (day of year; December first, then January–February)")
    fig.suptitle("Daily results on the test days (all 43 buses)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "daily_calibration.png")


def representative_figures(out):
    models = _models(out)
    test = _arrays(out, "test")
    order = test["bus_order"].tolist()
    q99 = {n: m.quantile_multiplier(0.99) * m.multiplier for n, m in models.items()}  # in sigma units
    q50 = {n: m.quantile_multiplier(0.5) * m.multiplier for n, m in models.items()}
    for label, day in REPRESENTATIVE_DAYS.items():
        rows = test["day"] == day
        hours = (test["step"][rows] % 96) / 4.0
        fig, axes = plt.subplots(len(REPRESENTATIVE_BUSES), 2, figsize=(13, 9), sharex=True)
        for r, (role, bus) in enumerate(REPRESENTATIVE_BUSES.items()):
            j = order.index(bus)
            y, mu, sd = test["y"][rows, j], test["mu"][rows, j], np.sqrt(test["var"][rows, j])
            ax = axes[r, 0]
            ax.fill_between(hours, mu - q99["T"] * sd, mu + q99["T"] * sd, color=COLORS["T"], alpha=0.18, lw=0,
                            label="T 99 % band")
            ax.fill_between(hours, mu - q50["T"] * sd, mu + q50["T"] * sd, color=COLORS["T"], alpha=0.35, lw=0,
                            label="T 50 % band")
            for sign in (-1, 1):
                ax.plot(hours, mu + sign * q99["G"] * sd, color=COLORS["G"], lw=0.9, ls="--",
                        label="G 99 % band" if sign == 1 else None)
                ax.plot(hours, mu + sign * q50["G"] * sd, color=COLORS["G"], lw=0.9, ls=":",
                        label="G 50 % band" if sign == 1 else None)
            ax.plot(hours, mu, color=INK2, lw=1.2, label="mean (all models)")
            ax.plot(hours, y, color=INK, lw=1.2, label="truth")
            ax.set_ylabel(f"|V| bus {bus} (p.u.)")
            ax.set_title(f"{role}: bus {bus}")
            ax = axes[r, 1]
            z = (y - mu) / sd
            ax.plot(hours, z, ls="none", marker="o", ms=2.5, color=INK, label="z = (y − μ)/σ")
            for name in MODELS:
                for sign in (-1, 1):
                    ax.axhline(sign * q99[name], color=COLORS[name], lw=1.0,
                               label=f"{name} 99 % limit" if sign == 1 else None)
            ax.set_ylabel("z")
        for col, anchor, loc in ((0, (0.01, 0.0), "lower left"), (1, (0.99, 0.0), "lower right")):
            handles, labels = axes[0, col].get_legend_handles_labels()
            fig.legend(handles, labels, loc=loc, bbox_to_anchor=anchor, ncol=len(handles), fontsize=8)
        axes[-1, 0].set_xlabel("hour of day")
        axes[-1, 1].set_xlabel("hour of day")
        fig.suptitle(f"Test day {day} ({label.replace('_', ' ')} by summed measured P): bands of G and T (left); "
                     f"standardized errors and 99 % limits (right; G_c limits = {models['G_c'].multiplier:.3f} × G)", x=0.01, ha="left",
                     color=INK)
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        _save(fig, out / "figures" / f"representative_day_{label}.png")


def calibration_figure(out):
    prof = pd.read_csv(out / "metrics" / "calibration_nu_profile.csv")
    folds = pd.read_csv(out / "metrics" / "calibration_cv_folds.csv")
    with open(out / "frozen_parameters.json", encoding="utf-8") as file:
        nu = json.load(file)["parameters"]["T"]["nu"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(prof["nu"], prof["objective_minus_optimum"], marker="o", ms=3, color=COLORS["T"])
    ax.axvline(nu, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("ν (k re-optimized)")
    ax.set_ylabel("mean NLPD − optimum (nats)")
    ax.set_title(f"Profile on the 15 calibration days (optimum ν = {nu:.2f})")
    ax = axes[1]
    x = np.arange(len(folds))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.plot(x - 0.1, folds["nlpd_G_c"] - folds["nlpd_G"], ls="none", marker="o", ms=4, color=COLORS["G_c"],
            label="G_c − G")
    ax.plot(x + 0.1, folds["nlpd_T"] - folds["nlpd_G"], ls="none", marker="o", ms=4, color=COLORS["T"],
            label="T − G")
    ax.set_xticks(x)
    ax.set_xticklabels(folds["held_out_day"].astype(str), fontsize=7)
    ax.set_xlabel("held-out calibration day")
    ax.set_ylabel("held-out NLPD difference (nats)")
    ax.set_title("Leave-one-day-out cross-validation")
    ax.legend(loc="lower left")
    fig.suptitle("Calibration stage (calibration days only)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, out / "figures" / "calibration_stage.png")


def make_figures(out):
    _style()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    reliability_figure(out)
    pit_figure(out)
    tails_figure(out)
    bus_figure(out)
    daily_figure(out)
    representative_figures(out)
    calibration_figure(out)
