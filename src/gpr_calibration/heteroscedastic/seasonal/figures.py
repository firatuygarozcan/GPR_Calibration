"""Static figures of the four-season experiment (read from the evaluation outputs only).

Colours: the reference categorical palette, slots 1-3 (A blue, B orange, C aqua),
validated all-pairs; at most three series share a panel. Contrasts and
seasons are shown as small multiples with one ink, so identity never depends
on colour alone.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import paths, protocol  # noqa: E402

COLORS = {"A_homoscedastic": "#257de0", "B_heteroscedastic": "#f47230", "C_constant_refit": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SHORT = {"A_homoscedastic": "A", "B_heteroscedastic": "B", "C_constant_refit": "C", "D1_cv_best": "D1",
         "D2_variance_matched_B": "D2"}
CONTRAST_LABELS = {("B_heteroscedastic", "A_homoscedastic"): "B − A (primary)",
                   ("C_constant_refit", "A_homoscedastic"): "C − A (level re-estimate)",
                   ("D2_variance_matched_B", "A_homoscedastic"): "D2 − A (redistribution at A's width)",
                   ("B_heteroscedastic", "D2_variance_matched_B"): "B − D2 (global width change of B)",
                   ("B_heteroscedastic", "C_constant_refit"): "B − C",
                   ("D1_cv_best", "A_homoscedastic"): "D1 − A (CV-best class)"}
SEASON_LABEL = {"winter": "winter*", "spring": "spring", "summer": "summer", "autumn": "autumn"}
CONDITION_LABEL = {"load_level": "load (dev. tertiles)", "min_voltage_level": "min. voltage (dev. tertiles)",
                   "pv_level": "PV generation", "reverse_flow_trafo": "reverse flow (transformer)",
                   "reverse_flow_aggregated": "reverse flow (aggregated)", "time_of_day": "time of day"}


def _style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def contrasts_forest(root, out):
    table = pd.read_csv(paths.overall_directory(root) / "contrasts_all_seasons.csv")
    table = table[table["scope"] == "all_predicted_buses"]
    pooled = pd.read_csv(paths.overall_directory(root) / "pooled_primary.csv")
    fig, axes = plt.subplots(len(CONTRAST_LABELS), 2, figsize=(11, 1.55 * len(CONTRAST_LABELS) + 0.9))
    for i, (pair, label) in enumerate(CONTRAST_LABELS.items()):
        for k, score in enumerate(("nlpd", "crps")):
            ax = axes[i, k]
            sub = table[(table["configuration_a"] == pair[0]) & (table["configuration_b"] == pair[1]) &
                        (table["score"] == score)].set_index("season").reindex(protocol.SEASONS)
            labels = [SEASON_LABEL[s] for s in protocol.SEASONS]
            yy = list(np.arange(len(labels))[::-1])
            scale = 1e6 if score == "crps" else 1.0
            ax.errorbar(sub["mean_difference"] * scale, yy, xerr=[(sub["mean_difference"] - sub["ci95_low"]) * scale,
                                                                (sub["ci95_high"] - sub["mean_difference"]) * scale],
                        fmt="o", ms=4, color=INK, ecolor=INK2, elinewidth=1.2, capsize=0)
            if pair == protocol.PRIMARY_CONTRAST:
                p = pooled[pooled["score"] == score]
                for j, (_, r) in enumerate(p.iterrows()):
                    y0 = -1 - j
                    ax.errorbar([r["mean_difference_B_minus_A"] * scale], [y0],
                                xerr=[[(r["mean_difference_B_minus_A"] - r["ci95_low"]) * scale],
                                      [(r["ci95_high"] - r["mean_difference_B_minus_A"]) * scale]],
                                fmt="D", ms=4, color=INK, ecolor=INK2, elinewidth=1.2)
                    labels.append("pooled: " + r["pool"])
                    yy.append(y0)
            ax.set_yticks(yy)
            ax.set_yticklabels(labels, fontsize=8)
            if k == 1:
                ax.tick_params(labelleft=False)
            ax.set_ylim(min(yy) - 0.6, max(yy) + 0.6)
            ax.axvline(0, color="#999999", lw=1)
            _style(ax)
            unit = "NLPD (nats)" if score == "nlpd" else "CRPS (10⁻⁶ p.u.)"
            ax.set_title(f"{label} · {unit}", fontsize=8.5, color=INK, loc="left")
    fig.suptitle("Test-day contrasts, all 43 buses (95 % moving-block bootstrap intervals; negative = first is better)\n"
                 "* winter test days were inspected in the original experiment: re-analysis, not independent validation",
                 fontsize=9, color=INK, y=1.0)
    fig.tight_layout()
    _save(fig, out / "contrasts_forest.png")


def conditions(root, out):
    rows = []
    for season in protocol.SEASONS:
        t = pd.read_csv(paths.evaluation_directory(season, root) / "contrasts_by_condition.csv")
        rows.append(t[(t["scope"] == "all_predicted_buses") & (t["score"] == "nlpd") &
                      (t["configuration_a"] == "B_heteroscedastic") & (t["configuration_b"] == "A_homoscedastic")])
    t = pd.concat(rows)
    variables = list(CONDITION_LABEL)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, variable in zip(axes.ravel(), variables):
        sub = t[t["condition"] == variable]
        labels, yy, k = [], [], 0
        for season in protocol.SEASONS:
            for _, r in sub[sub["season"] == season].iterrows():
                yy.append(k)
                labels.append(f"{SEASON_LABEL[season]} · {r['bin']} (n={int(r['n_timesteps'])})")
                ax.errorbar(r["mean_difference"], -k, xerr=[[r["mean_difference"] - r["ci95_low"]],
                                                             [r["ci95_high"] - r["mean_difference"]]],
                            fmt="o", ms=3.5, color=INK, ecolor=INK2, elinewidth=1.1)
                k += 1
            k += 0.6
        ax.set_yticks([-y for y in yy])
        ax.set_yticklabels(labels, fontsize=7)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(CONDITION_LABEL[variable], fontsize=9, color=INK)
        _style(ax)
    fig.suptitle("B − A NLPD by operating condition (all buses; thresholds from development days; 95 % block-bootstrap "
                 "intervals over days)", fontsize=9.5, color=INK)
    fig.tight_layout()
    _save(fig, out / "conditions_B_minus_A.png")


def multipliers(root, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
    for k, season in enumerate(protocol.SEASONS):
        d = paths.evaluation_directory(season, root)
        pred = pd.read_parquet(d / "test_predictions.parquet", columns=["w_A", "w_B"])
        m = (pred["w_B"] / pred["w_A"]).to_numpy()
        ax = axes[0, k]
        ax.hist(np.log2(m), bins=60, color=COLORS["B_heteroscedastic"], edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(f"{SEASON_LABEL[season]}: B / A residual variance", fontsize=9, color=INK)
        ax.set_xlabel("log₂ multiplier", fontsize=8, color=INK2)
        _style(ax)
        prof = pd.read_csv(d / "multiplier_by_hour.csv")
        ax = axes[1, k]
        ax.plot(prof["hour"], prof["multiplier_B_heteroscedastic"], color=COLORS["B_heteroscedastic"], lw=2, label="B")
        ax.plot(prof["hour"], prof["multiplier_C_constant_refit"], color=COLORS["C_constant_refit"], lw=2, label="C")
        ax.axhline(1, color=COLORS["A_homoscedastic"], lw=1.5, label="A (= 1)")
        ax.set_xlabel("hour of day", fontsize=8, color=INK2)
        ax.set_title("mean multiplier by hour", fontsize=9, color=INK)
        _style(ax)
        if k == 0:
            ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, out / "multipliers.png")


def input_dependence(root, out):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, season in zip(axes, protocol.SEASONS):
        t = pd.read_csv(paths.evaluation_directory(season, root) / "input_dependence_check.csv")
        x = t["predicted_variance_ratio_B_over_A"]
        ax.plot(x, t["observed_mean_z2_under_A"], "o-", color=COLORS["A_homoscedastic"], ms=4, lw=1.5, label="z² under A")
        ax.plot(x, t["observed_mean_z2_under_B"], "s-", color=COLORS["B_heteroscedastic"], ms=4, lw=1.5, label="z² under B")
        lo, hi = float(x.min()), float(x.max())
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=1, ls="--", label="z²_A = predicted ratio")
        ax.set_xscale("log")
        ax.set_yscale("log")
        grid = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4) if hi / lo < 2.5 else (0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
        ticks = [t for t in grid if lo / 1.05 <= t <= hi * 1.05]
        for axis, values in ((ax.xaxis, ticks), (ax.yaxis, (0.4, 0.6, 1.0, 1.5, 2.0, 3.0))):
            axis.set_major_locator(mticker.FixedLocator(values))
            axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
            axis.set_minor_locator(mticker.NullLocator())
        ax.set_title(SEASON_LABEL[season], fontsize=9, color=INK)
        ax.set_xlabel("deciles of predicted (v_lat+w_B)/(v_lat+w_A)", fontsize=8, color=INK2)
        _style(ax)
    axes[0].set_ylabel("mean squared standardized error", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Model-free check of input dependence: does A's squared standardized error rise where B predicts more "
                 "variance?", fontsize=9.5, color=INK)
    fig.tight_layout()
    _save(fig, out / "input_dependence.png")


def bus_wise(root, out):
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.2), sharey=True)
    for ax, season in zip(axes, protocol.SEASONS):
        t = pd.read_csv(paths.evaluation_directory(season, root) / "contrasts_by_bus.csv")
        t = t[(t["configuration_a"] == "B_heteroscedastic") & (t["configuration_b"] == "A_homoscedastic") &
              (t["score"] == "nlpd")].reset_index(drop=True)
        y = np.arange(len(t))
        for flag, marker, label in ((True, "o", "measured"), (False, "^", "unmeasured")):
            s = t["measured_flag"] == flag
            ax.errorbar(t.loc[s, "mean_difference"], y[s], xerr=[t.loc[s, "mean_difference"] - t.loc[s, "ci95_low"],
                                                                t.loc[s, "ci95_high"] - t.loc[s, "mean_difference"]],
                        fmt=marker, ms=3.5, color=INK if flag else INK2, ecolor="#bbbbbb", elinewidth=1, label=label)
        ax.set_yticks(y)
        ax.set_yticklabels(t["bus"].astype(str), fontsize=6)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(f"{SEASON_LABEL[season]}: B − A NLPD by bus", fontsize=9, color=INK)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, out / "bus_wise_B_minus_A.png")


def daily_differences(root, out):
    fig, axes = plt.subplots(4, 1, figsize=(12, 8.4))
    for ax, season in zip(axes, protocol.SEASONS):
        daily = pd.read_csv(paths.evaluation_directory(season, root) / "metrics_daily.csv")
        daily = daily[daily["scope"] == "all_predicted_buses"]
        pivot = daily.pivot(index="day_of_year", columns="configuration", values="nlpd").sort_index()
        x = np.arange(len(pivot))
        d = pivot["B_heteroscedastic"] - pivot["A_homoscedastic"]
        ax.bar(x, d, color=[COLORS["B_heteroscedastic"] if v < 0 else "#9c9c9c" for v in d], width=0.8)
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(x[::5])
        ax.set_xticklabels(pivot.index[::5], fontsize=7)
        ax.set_ylabel("B − A NLPD", fontsize=8, color=INK2)
        ax.set_title(f"{SEASON_LABEL[season]}: daily NLPD difference (orange: B better)", fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("test day of year", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, out / "daily_differences.png")


def representative_days(root, out):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
    for k, season in enumerate(protocol.SEASONS):
        d = paths.evaluation_directory(season, root)
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        day = summary["representative_days"]["median_B_minus_A_nlpd"]
        record = json.loads((paths.development_directory(season, root) / "frozen_models.json").read_text())
        pred = pd.read_parquet(d / "test_predictions.parquet", filters=[("day_of_year", "==", day)])
        unmeasured = pred[~pred["measured_flag"]]
        w0 = dict(zip(record["bus_order"], record["gp"]["w0_physical"]))
        buses = sorted(unmeasured["bus"].unique(), key=lambda b: w0[b])
        bus = buses[len(buses) // 2]  # unmeasured bus with the median w0 (fixed rule, not test-derived)
        p = pred[pred["bus"] == bus].sort_values("step_in_day")
        hours = p["step_in_day"].to_numpy() / 4
        ax = axes[0, k]
        ax.plot(hours, p["y_true"], color=INK, lw=1.6, label="truth")
        ax.plot(hours, p["mean"], color=INK2, lw=1.2, ls="--", label="GP mean")
        for name in ("A_homoscedastic", "B_heteroscedastic"):
            sd = np.sqrt(p["v_lat"] + p[f"w_{name.split('_')[0]}"])
            ax.fill_between(hours, p["mean"] - 1.96 * sd, p["mean"] + 1.96 * sd, color=COLORS[name], alpha=0.15, lw=0)
            ax.plot(hours, p["mean"] + 1.96 * sd, color=COLORS[name], lw=1.1)
            ax.plot(hours, p["mean"] - 1.96 * sd, color=COLORS[name], lw=1.1, label=f"95 % {SHORT[name]}")
        ax.set_title(f"{SEASON_LABEL[season]} day {day}, bus {bus} (unmeasured)", fontsize=9, color=INK)
        _style(ax)
        ax = axes[1, k]
        for name in ("A_homoscedastic", "B_heteroscedastic", "C_constant_refit"):
            ax.plot(hours, np.sqrt(p["v_lat"] + p[f"w_{name.split('_')[0]}"]) * 1e4, color=COLORS[name], lw=1.8,
                    label=f"σ {SHORT[name]}")
        ax.plot(hours, np.abs(p["y_true"] - p["mean"]) * 1e4, color=INK, lw=0.8, alpha=0.6, label="|error|")
        ax.set_xlabel("hour of day", fontsize=8, color=INK2)
        ax.set_ylabel("10⁻⁴ p.u." if k == 0 else "", fontsize=8, color=INK2)
        _style(ax)
        if k == 0:
            axes[0, k].legend(fontsize=7, frameon=False)
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Representative test day per season: the day with the median B − A NLPD difference (fixed rule)",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    _save(fig, out / "representative_days.png")


def winter_comparison(root, out):
    path = paths.overall_directory(root) / "winter_original_vs_corrected_metrics.csv"
    if not path.exists():
        return
    t = pd.read_csv(path).set_index("variant")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, (col, label, scale) in zip(axes, (("nlpd", "NLPD (nats)", 1), ("crps", "CRPS (10⁻⁶ p.u.)", 1e6),
                                              ("coverage_95", "95 % coverage", 100))):
        vals = t[col] * scale
        ax.scatter(vals, range(len(vals)), s=36, zorder=3,
                   color=[COLORS.get({"A": "A_homoscedastic", "B": "B_heteroscedastic",
                                      "C": "C_constant_refit"}[v[-1]]) for v in vals.index])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(vals.index, fontsize=8)
        lo, hi = float(vals.min()), float(vals.max())
        ax.set_xlim(lo - 0.15 * (hi - lo + 1e-12), hi + 0.15 * (hi - lo + 1e-12))
        ax.set_title(label, fontsize=9, color=INK)
        _style(ax)
    fig.suptitle("Winter: original (protocol-deviating) vs corrected models on the same, previously inspected test days",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    _save(fig, out / "winter_original_vs_corrected.png")


def run(root=None, log=print):
    from ...config import RESULTS_ROOT
    root = RESULTS_ROOT if root is None else root
    out = paths.results_root(root) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for fn in (contrasts_forest, conditions, multipliers, input_dependence, bus_wise, daily_differences,
               representative_days, winter_comparison):
        fn(root, out)
        log(f"figure: {fn.__name__}")
    return out
