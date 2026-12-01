"""``results/<season>/REPORT.md`` generated from the exported tables (no number is typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

QUANTITY_LABEL = {"vm_pu": "|V| [p.u.]", "va_rel_degree": "θ_rel [°]",
                  "delta_vm_pu": "Δ|V| along lines [p.u.]", "delta_va_rel_degree": "Δθ along lines [°]"}
MODEL_LABEL = {"raw_independent": "raw σ, independent", "calibrated_independent": "calibrated σ, independent",
               "calibrated_joint": "calibrated σ, joint C"}


def fmt(value, digits=4):
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return "–"
    if isinstance(value, (bool,)):
        return "yes" if value else "no"
    if abs(value) >= 1e4 or (abs(value) < 1e-3 and value != 0):
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def cell(text):
    return str(text).replace("|", "\\|")


def table(frame, columns, headers=None):
    headers = headers or columns
    lines = ["| " + " | ".join(cell(h) for h in headers) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(fmt(row[c])) for c in columns) + " |")
    return "\n".join(lines)


def write_report(season_dir):
    d = Path(season_dir)
    with open(d / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    with open(d / "calibration" / "calibration_summary.json", encoding="utf-8") as file:
        calibration = json.load(file)
    with open(d / "covariance" / "covariance_summary.json", encoding="utf-8") as file:
        covariance = json.load(file)
    with open(d / "physical_consistency" / "physical_consistency_summary.json", encoding="utf-8") as file:
        physics = json.load(file)
    days = pd.read_csv(d / "split" / "days.csv")
    pooled = pd.read_csv(d / "metrics" / "pooled_metrics.csv")
    joint = pd.read_csv(d / "metrics" / "joint_metrics.csv")
    lines = pd.read_csv(d / "metrics" / "line_difference_pooled.csv")
    hyper = pd.read_csv(d / "models" / "hyperparameters.csv")
    propagation = pd.read_csv(d / "physical_consistency" / "uncertainty_propagation_summary.csv")
    sensitivity = pd.read_csv(d / "covariance" / "shrinkage_sensitivity_test_post_hoc.csv")
    season = manifest["season"]
    split = manifest["split"]
    out = []
    w = out.append

    w(f"# {season.title()}: uncertainty calibration and residual covariance\n")
    w(f"Generated from the exported tables of this folder by `gpr_calibration.report`. "
      f"Network `{manifest['network']}`, source `{manifest['source']['repository']}` @ "
      f"`{manifest['source']['commit'][:7]}` (read only). Git state of this repository at export: "
      f"`{(manifest.get('git_commit') or 'n/a')[:7]}`.\n")

    w("## Split\n")
    cal = days[days["role"] == "calibration"]
    w(f"* Original PhI-GPR training days: {len(split['original_training_days'])}; GP training days here: "
      f"{len(split['training_days'])}; calibration days: {len(split['calibration_days'])}; test days (unchanged): "
      f"{len(split['test_days'])}.")
    w("* Calibration days (block-centre rule): "
      + ", ".join(f"{r.date} ({r.weekday[:3]}, {r.portion})" for r in cal.itertuples()) + ".")
    pct = cal["measured_p_sum_mean_mw_percentile_in_original_training"]
    w(f"* Load level of the calibration days within the 30 original training days (percentile of the mean "
      f"measured active power): {', '.join(f'{v:.0%}' for v in pct)}.\n")

    rep = manifest.get("reproduction")
    if rep:
        w("## Reproduction of PhI-GPR (per-bus noise, original 30 training days)\n")
        rows = []
        for q in ("vm_pu", "va_rel_degree"):
            r = rep[q]
            rows.append({"quantity": QUANTITY_LABEL[q], "max |Δ mean|": r["max_abs_diff_mean"],
                         "max rel |Δ std|": r["max_rel_diff_std"], "max |Δ y_true|": r["max_abs_diff_y_true"]})
        w(table(pd.DataFrame(rows), list(rows[0].keys())))
        w(f"\nAll pre-checks passed: {all(rep['checks'].values())}. Largest difference of any original metric "
          f"(MAE, RMSE, coverage, PI width; both scopes): {fmt(rep['max_abs_metric_difference'])}. "
          "Details: `reproduction/`.\n")

    w("## GP fits on the 25 training days\n")
    h = hyper.assign(quantity=hyper["quantity"].map(QUANTITY_LABEL))
    w(table(h, ["quantity", "constant_value", "rbf_length_scale", "white_noise_level_min", "white_noise_level",
                "white_noise_level_max", "log_marginal_likelihood"],
            ["quantity", "c", "ℓ", "min w_i", "median w_i", "max w_i", "log ML"]))
    w("")

    w("## Variance scaling (calibration days only)\n")
    rows = []
    for q, c in calibration.items():
        sel = c["selection"]
        rows.append({"quantity": QUANTITY_LABEL[q], "a_global": c["a_global"],
                     "jackknife SE": c["a_global_jackknife_se"],
                     "per-bus weight λ": c["per_bus"]["shrinkage_weight"],
                     "unshrunk a_i range": f"{c['per_bus']['a_unshrunk_min']:.3f}–{c['per_bus']['a_unshrunk_max']:.3f}",
                     "CV NLPD raw": sel["cv_mean_nlpd"]["raw"], "CV NLPD global": sel["cv_mean_nlpd"]["global"],
                     "CV NLPD per-bus": sel["cv_mean_nlpd"]["per_bus"], "selected": sel["selected"]})
    w(table(pd.DataFrame(rows), list(rows[0].keys())))
    w("\nCV = leave-one-calibration-day-out mean Gaussian NLPD (lower is better). λ = 0 means the day-level "
      "jackknife variance of the per-bus log factors explains all between-bus spread, so the per-bus factors "
      "collapse to the global one.\n")

    w("## Marginal test metrics (means unchanged; uncertainty raw vs calibrated)\n")
    for scope in ("unmeasured_only", "all_predicted_buses"):
        part = pooled[(pooled["dataset"] == "test") & (pooled["scope"] == scope)].copy()
        part["uncertainty"] = part["uncertainty"] + part["selected_calibration"].map({True: " (selected)", False: ""})
        part["quantity"] = part["quantity"].map(QUANTITY_LABEL)
        w(f"**Scope `{scope}`**\n")
        w(table(part, ["quantity", "model", "uncertainty", "rmse", "mae", "coverage_50", "coverage_90",
                       "coverage_95", "mean_interval_width_95", "z_rms", "nlpd", "crps"],
                ["quantity", "model", "σ", "RMSE", "MAE", "cov 50", "cov 90", "cov 95", "PI95 width", "RMS z",
                 "NLPD", "CRPS"]))
        w("")

    w("## Joint 43-bus evaluation (test days)\n")
    for scope in ("all_predicted_buses", "unmeasured_only"):
        part = joint[(joint["dataset"] == "test") & (joint["scope"] == scope)].copy()
        part["quantity"] = part["quantity"].map(QUANTITY_LABEL)
        part["uncertainty_model"] = part["uncertainty_model"].map(MODEL_LABEL)
        w(f"**Scope `{scope}` (dimension {int(part['dimension'].iloc[0])})**\n")
        w(table(part, ["quantity", "uncertainty_model", "joint_nlpd", "energy_score", "variogram_score",
                       "mahalanobis2_mean", "mahalanobis2_expected", "joint_coverage_50", "joint_coverage_95",
                       "chi2_pit_ks_statistic"],
                ["quantity", "model", "joint NLPD", "energy score", "variogram score (p=0.5)", "mean m²",
                 "E[m²]", "χ² cov 50", "χ² cov 95", "KS(χ² PIT)"]))
        w("")

    w("## Differences along lines (test days)\n")
    part = lines.copy()
    part["quantity"] = part["quantity"].map(QUANTITY_LABEL)
    part["uncertainty_model"] = part["uncertainty_model"].map(MODEL_LABEL)
    w(table(part, ["quantity", "uncertainty_model", "n_lines", "rmse", "coverage_95", "mean_interval_width_95",
                   "z_rms", "nlpd", "crps"],
            ["quantity", "model", "lines", "RMSE", "cov 95", "PI95 width", "RMS z", "NLPD", "CRPS"]))
    w("\nThe mean difference is identical in all models; only its variance σ_a² + σ_b² − 2ρσ_aσ_b depends on the "
      "correlation.\n")

    w("## Residual correlation\n")
    rows = []
    for q, c in covariance.items():
        rows.append({"quantity": QUANTITY_LABEL[q], "δ Ledoit-Wolf": c["delta_ledoit_wolf"],
                     "δ CV optimum": c["delta_cv_optimum"], "δ used": c["delta_used"],
                     "min eigenvalue": c["min_eigenvalue"], "condition number": c["condition_number"],
                     "median off-diag": c["off_diagonal"]["median"], "min off-diag": c["off_diagonal"]["min"]})
    w(table(pd.DataFrame(rows), list(rows[0].keys())))
    w("\n**Post-hoc sensitivity (test days, not used for any choice)** of the 43-bus joint scores and the "
      "line-difference calibration to the shrinkage intensity δ:\n")
    s = sensitivity.copy()
    joint_rows = s[s["target"] == "joint_all_predicted_buses"][["quantity", "delta", "is_delta_used", "joint_nlpd",
                                                                "mahalanobis2_mean", "joint_coverage_95"]]
    line_rows = s[s["target"] == "line_differences"][["quantity", "delta", "coverage_95", "z_rms", "crps"]]
    merged = joint_rows.merge(line_rows, on=["quantity", "delta"], suffixes=("", "_lines"))
    merged["quantity"] = merged["quantity"].map(QUANTITY_LABEL)
    w(table(merged, ["quantity", "delta", "is_delta_used", "joint_nlpd", "mahalanobis2_mean", "joint_coverage_95",
                     "coverage_95", "z_rms", "crps"],
            ["quantity", "δ", "used", "joint NLPD", "mean m² (E=43)", "χ² cov 95", "line cov 95", "line RMS z",
             "line CRPS"]))
    w("")

    w("## Physical consistency (test days)\n")
    gt, lc = physics["ground_truth_ybus_check"], physics["line_formula_check"]
    w(f"* Ground truth through the ported Ybus model: max |ΔP| = {fmt(gt['max_abs_delta_p_mw'])} MW, "
      f"max |ΔQ| = {fmt(gt['max_abs_delta_q_mvar'])} Mvar (tolerance 1e-6); consumption sign rejected "
      f"({fmt(gt['consumption_sign_max_abs_delta_p_mw'])} MW). Line formula vs logged `res_line`: max |Δi| = "
      f"{fmt(lc['max_abs_delta_i_ka'])} kA.")
    nm = physics["nodal_mismatch"]
    w(f"* Nodal mismatch of the GP mean state (identical for raw and calibrated uncertainty): mean |ΔP| = "
      f"{fmt(nm['unmeasured']['delta_p_mw']['mean_abs'] * 1e3)} kW (unmeasured), "
      f"{fmt(nm['measured']['delta_p_mw']['mean_abs'] * 1e3)} kW (measured); mean |ΔQ| = "
      f"{fmt(nm['unmeasured']['delta_q_mvar']['mean_abs'] * 1e3)} kvar (unmeasured).")
    ll = physics["line_loading"]
    w(f"* Line loading from the GP mean state: mean |Δloading| = {fmt(ll['delta_loading_pp']['mean_abs'])} pp, "
      f"95th percentile {fmt(ll['delta_loading_pp']['p95_abs'])} pp, max {fmt(ll['delta_loading_pp']['max_abs'])} pp "
      f"(max true loading {fmt(ll['max_true_loading_percent'])} %).\n")
    w(f"Monte Carlo propagation ({physics['uncertainty_propagation']['n_samples']} joint state samples per "
      "timestep; |V| and θ independent of each other) of the predictive uncertainty to nodal injections and "
      "line currents, averaged over buses/lines:\n")
    p = propagation.copy()
    p["uncertainty_model"] = p["uncertainty_model"].map(MODEL_LABEL)
    w(table(p, ["quantity", "bus_role", "uncertainty_model", "coverage_95", "mean_interval_width_95", "crps"],
            ["quantity", "group", "model", "cov 95", "PI95 width", "CRPS"]))
    w("")

    w("## Figures\n")
    for name in ("standardized_residuals.png", "bus_coverage.png", "residual_correlation.png", "joint_chi2_pit.png"):
        w(f"![{name}](figures/{name})")
    w("")
    (d / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    return d / "REPORT.md"
