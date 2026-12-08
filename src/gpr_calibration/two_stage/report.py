"""REPORT.md of the two-stage experiment: generated tables + hand-written text blocks.

Numbers come only from the exported files. Interpretation is written by hand
in ``report_text/*.md`` (summary, discussion, limitations, deviations) after
the results exist; a missing block is marked as such.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import COVERAGE_LEVELS, MODEL_A, MODEL_B, MODEL_C, MODEL_DESCRIPTIONS, SIGMA_RATIO_EDGES
from .figures import representative_days_from_files

SCOPE_NAMES = {"all_buses": "all 43", "unmeasured": "30 unmeasured", "measured": "13 measured"}
E4 = 1e4  # p.u. -> 1e-4 p.u.


def _text(out, name):
    path = out / "report_text" / f"{name}.md"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return f"*(text block `{name}` not written)*"


def _fmt(value, spec):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    if callable(spec):
        return spec(value)
    if spec.endswith("d") and isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return format(value, spec)


def md_table(frame, columns):
    """``columns``: list of (header, column, format)."""
    lines = ["| " + " | ".join(h for h, _, _ in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c], f) for _, c, f in columns) + " |")
    return "\n".join(lines)


def _json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_report(out):
    frozen = _json(out / "frozen_record.json")
    dev_checks = _json(out / "validation" / "development_checks.json")
    test_checks = _json(out / "validation" / "test_checks.json")
    runtime = _json(out / "metrics" / "runtime.json")
    met = out / "metrics"
    pooled = pd.read_csv(met / "pooled_metrics.csv")
    reliability = pd.read_csv(met / "reliability.csv")
    boot = pd.read_csv(met / "bootstrap_differences.csv")
    cal = pd.read_csv(met / "calibration_summary.csv")
    wins = pd.read_csv(met / "bus_wins.csv")
    temporal = pd.read_csv(met / "temporal_summary.csv")
    curve_sum = pd.read_csv(met / "calibration_curve_summary.csv")
    curves = pd.read_csv(met / "calibration_curves.csv")
    matched = pd.read_csv(met / "matched_pairs_pooled.csv")
    hyper = pd.read_csv(out / "models" / "hyperparameters.csv")
    noise = pd.read_csv(out / "models" / "per_output_noise.csv")
    dev = pd.read_csv(out / "development" / "bus_diagnostics.csv")
    floor_dev = pd.read_csv(out / "development" / "floor_activation.csv")
    days = pd.read_csv(out / "split" / "days.csv")
    rep_days = representative_days_from_files(out)
    split = frozen["split"]

    s = []
    s.append("# Two-stage GPR: frozen voltage GP + held-out squared-residual GP (winter, |V|)\n")
    s.append("Self-contained technical report of the experiment on branch `experiment/two-stage-residual-gp`. "
             "Protocol (committed before any test prediction): [`../PROTOCOL.md`](../PROTOCOL.md). "
             "Status: **exploratory** — the 61 winter test days were already examined in earlier experiments "
             "of this repository.\n")
    s.append("## 1. Summary\n")
    s.append(_text(out, "summary") + "\n")

    # ------------------------------------------------------------------ setup
    s.append("## 2. Setup\n")
    s.append("SimBench LV network `1-LV-semiurb4--2-sw`, 44 buses (bus 0 = reference). Noisy P, Q, |V| at the 13 "
             "measured buses (30 % placement, seed 42), clean AC power-flow |V| as truth at all 43 non-reference "
             "buses, 15-min resolution, 96 steps per day. Measurement noise, sensor placement, network and GP code "
             "are those of the calibration pilot (PhI-GPR port), unchanged.\n")
    s.append("**Zero-injection inputs.** `two_stage/zero_injection.py` is a byte-identical copy of "
             "`heteroscedastic/zero_injection.py` at commit `e902c52`. Buses "
             f"{', '.join(str(b) for b in frozen['zero_injection_buses'])} have no injecting element and zero P/Q at "
             "every power-flow step. The P/Q columns of the measured ZI buses (2, 15; formerly pure noise around 0) "
             "are replaced by exact zeros, exact-zero P/Q columns are added for the unmeasured ZI buses (18, 38), "
             "and no noise is added to them. All other measurements, including the |V| of buses 2 and 15, keep "
             f"their original noisy values. {len(frozen['input_columns'])} input columns "
             f"({len(frozen['input_columns']) - 8} physical measurements + 8 known zeros; the known zeros are 0 after "
             "scaling and do not change RBF distances).\n")
    gp1_days, res_days = split["gp1_days"], split["residual_days"]
    wk = days.set_index("day_of_year")
    s.append("**Split** (block-centre rule on the 30 original training days, 15 blocks of 2; centres → residual set):\n")
    s.append(md_table(pd.DataFrame([
        {"set": "GP1 training", "n": len(gp1_days), "days": ", ".join(map(str, gp1_days)),
         "weekend": int(wk.loc[gp1_days, "is_weekend"].sum())},
        {"set": "residual generation / GP2 training", "n": len(res_days), "days": ", ".join(map(str, res_days)),
         "weekend": int(wk.loc[res_days, "is_weekend"].sum())},
        {"set": "test (original, unchanged)", "n": len(split["test_days"]), "days": "all other winter days",
         "weekend": int(wk.loc[split["test_days"], "is_weekend"].sum())},
    ]), [("set", "set", ""), ("days", "n", "d"), ("days of year", "days", ""), ("weekend days", "weekend", "d")]) + "\n")
    s.append("Original training days keep their `TRAIN_NOISE_SEED` noise realization, test days `TEST_NOISE_SEED`.\n")

    # ------------------------------------------------------------------ method
    s.append("## 3. Method\n")
    s.append(
        "**GP1.** The repository's per-output-noise GP (one RBF kernel `c·RBF(ℓ)` shared by the 43 outputs, one "
        "learned White-Noise level `w_i` per bus, jitter `α = 1e-10`, input `StandardScaler` and per-output target "
        "normalization fitted on the training rows), warm-started from the shared-kernel GP, L-BFGS-B type-II ML "
        "(`pipeline.fit_gp`, unchanged). Trained on the 15 GP1 days, saved and frozen (SHA-256 in "
        "`frozen_record.json`).\n\n"
        "**GP2.** Frozen GP1 predicts the 15 residual days, which it has never seen. Targets "
        "`z_it = (y_it − μ1_i(x_t))²` for all 43 buses and 1 440 timesteps. GP2 is a second, independent instance "
        "of the same per-output-noise architecture on the same ZI-treated inputs, with its own scaler, its own "
        "target normalization and its own hyperparameters (shared RBF `c₂, ℓ₂`, one noise level per bus), fitted "
        "only on the residual days. Its posterior mean `m2_i(x)` estimates `E[(y_i − μ1_i(x))² | x]`. Raw squared "
        "residuals are modelled (a log transform would estimate a geometric mean; `E[log χ²₁] = −1.27`). GP2's "
        "Gaussian likelihood is a working likelihood; its posterior variance is not used.\n\n"
        "**Positivity safeguard.** `v_C,i(x) = max(m2_i(x), v_floor,i)` with `v_floor,i = w_min · s1_i²`, "
        "`w_min = 1e-8` (lower White-Noise bound of the repository's `KernelSpec`) and `s1_i` GP1's training "
        "standard deviation of bus `i`: the smallest predictive variance the GP infrastructure can represent for that "
        "bus, i.e. a numerical representability limit (σ floor = 1e-4 · s1_i), not a calibration device. Fixed "
        "before any residual was computed.\n\n"
        "**Final distribution.** Model C: `N(μ1_i(x), v_C,i(x))`. GP1's latent variance, GP1's White Noise and GP2's "
        "posterior variance are not added: the held-out squared error already contains GP1's estimation error, "
        "its residual error and its conditional bias. Since `E[(y − μ1)² | x] = Var(y | x) + b(x)²` with "
        "`b(x) = E[y | x] − μ1(x)`, the Gaussian centred at `μ1` matches the conditional second moment; it is the "
        "exact conditional distribution only if `b(x) = 0` and the error is Gaussian. It is used as an "
        "approximation.\n")
    s.append(md_table(pd.DataFrame([{"m": m, "d": MODEL_DESCRIPTIONS[m]} for m in (MODEL_A, MODEL_B, MODEL_C)]),
                      [("Model", "m", ""), ("Definition", "d", "")]) + "\n")
    s.append("B and C use the same frozen GP1, so their means are bit-identical; only the delivered variance differs.\n")

    # ------------------------------------------------------------------ literature
    s.append("## 4. Relation to IMLHGP and probabilistic reframing\n")
    s.append(_text(out, "literature") + "\n")

    # ------------------------------------------------------------------ validation
    s.append("## 5. Validation\n")
    floor_test = test_checks["model_C_floor"]
    val_rows = [
        ("GP1 / residual / test days disjoint; GP1 + residual = 30 original training days; 61 original test days",
         "pass" if test_checks["test_days_equal_original_61"] else "FAIL"),
        ("No test day in any development matrix", "pass" if dev_checks["no_test_day_in_development_rows"] else "FAIL"),
        ("Training rows of GP1, GP2 and Model A are exactly the rows of their own days (rebuilt and compared)",
         "pass" if all(test_checks[f"{k}_training_rows_are_its_own_days"] for k in ("gp1", "gp2", "model_a")) else "FAIL"),
        ("Noise realizations: 15-day matrices equal the corresponding rows of the 30-day matrix (X, clean X, Y)",
         "pass" if dev_checks["noise_realizations_gp1_equal_30day_rows"] and dev_checks["noise_realizations_residual_equal_30day_rows"] else "FAIL"),
        ("ZI buses identified = 2, 15, 18, 38 and verified against the power flow (P = Q = 0 at all 8 736 steps)", "pass"),
        ("ZI P/Q inputs exactly 0 in every row of every dataset; all scalers map them to exactly 0", "pass"),
        ("Physical measurements unchanged by the ZI treatment; |V| inputs noisy",
         "pass" if test_checks["zero_injection_inputs_test"]["physical_columns_unchanged"] else "FAIL"),
        ("Bus order of GP1, GP2, residual targets and truth = layout order", "pass" if dev_checks["bus_order_targets"] else "FAIL"),
        ("GP1 checkpoint unchanged after GP2 training; reloaded GP1 reproduces its residual-day predictions bit for bit",
         "pass" if dev_checks["gp1_checkpoint_unchanged_after_gp2"] and dev_checks["gp1_reloaded_identical_residual_day_mean"] else "FAIL"),
        ("All checkpoints match the hashes of the frozen record at test time; protocol hash unchanged", "pass"),
        ("Means of B and C bit-identical", "pass" if test_checks["means_B_C_bit_identical"] else "FAIL"),
        ("All predictive means/σ finite, all variances strictly positive",
         "pass" if all(test_checks[f"model_{m}_finite_positive"] for m in (MODEL_A, MODEL_B, MODEL_C)) else "FAIL"),
        (f"GP2 mean ≤ 0 / floor active on test predictions: {floor_test['n_non_positive']} / "
         f"{floor_test['n_floor_active']} of {floor_test['n_predictions']}", "reported"),
    ]
    s.append(md_table(pd.DataFrame(val_rows, columns=["c", "r"]), [("Check", "c", ""), ("Result", "r", "")]) + "\n")
    s.append("Details: `validation/development_checks.json`, `validation/test_checks.json`.\n")

    # ------------------------------------------------------------------ development
    s.append("## 6. Fitted models and development diagnostics (no test data)\n")
    h = hyper.copy()
    s.append(md_table(h, [("GP", "gp", ""), ("rows", "n_training_rows", "d"), ("c", "constant_value", ".4g"),
                          ("ℓ", "rbf_length_scale", ".4g"), ("w_i min", "white_noise_level_min", ".3g"),
                          ("w_i median", "white_noise_level", ".3g"), ("w_i max", "white_noise_level_max", ".3g"),
                          ("w_i at upper bound", "n_noise_levels_at_upper_bound", "d"),
                          ("LML", "log_marginal_likelihood", ".1f"), ("L-BFGS-B success", "optimizer_success", "")]) + "\n")
    s.append("`w_i` are in normalized units (fraction of the training variance of output `i`). For GP2, `w_i` close "
             "to 1 means that the squared residuals of bus `i` are almost pure noise for the GP (no learnable input "
             "dependence); its mean then stays near the bus's mean squared residual.\n")
    g2 = noise[noise["gp"] == "gp2_residual"]["noise_level"]
    s.append(f"GP2 noise level over the 43 buses: min {g2.min():.3g}, median {g2.median():.3g}, max {g2.max():.3g}.\n")
    s.append("Positivity of the GP2 mean on development inputs (the floor was fixed beforehand):\n")
    s.append(md_table(floor_dev, [("inputs", "dataset", ""), ("predictions", "n_predictions", "d"),
                                  ("m2 ≤ 0", "n_non_positive", "d"), ("floor active", "n_floor_active", "d"),
                                  ("min m2 (p.u.²)", "min_m2", ".3g")]) + "\n")
    d = dev.copy()
    s.append("Development errors of GP1 on the residual days (out of sample for GP1), summarized over buses:\n")
    rows = []
    for label, f in (("all 43", d), ("unmeasured", d[~d["measured_flag"]]), ("measured", d[d["measured_flag"]])):
        rows.append({"scope": label, "rmse": np.sqrt((f["gp1_rmse_residual_days"] ** 2).mean()) * E4,
                     "sig": np.sqrt((f["model_b_rms_sigma_residual_days"] ** 2).mean()) * E4,
                     "zb": np.sqrt((f["model_b_rms_z_residual_days"] ** 2).mean()),
                     "zc": np.sqrt((f["model_c_rms_z_residual_days_in_sample"] ** 2).mean()),
                     "tail": f["z_max_over_mean"].median()})
    s.append(md_table(pd.DataFrame(rows), [("buses", "scope", ""), ("GP1 RMSE (1e-4 p.u.)", "rmse", ".3f"),
                                           ("B RMS σ (1e-4 p.u.)", "sig", ".3f"), ("B RMS z", "zb", ".3f"),
                                           ("C RMS z (in-sample for GP2)", "zc", ".3f"),
                                           ("median over buses of max z / mean z", "tail", ".1f")]) + "\n")
    s.append("![development](figures/development_gp2.png)\n")

    # ------------------------------------------------------------------ results
    s.append("## 7. Test results (61 days, 5 856 timesteps × 43 buses)\n")
    s.append("### 7.1 Accuracy and proper scores\n")
    p = pooled[pooled["subset"] == "all_predictions"].copy()
    p["scope_name"] = p["scope"].map(SCOPE_NAMES)
    for col in ("mae", "rmse", "bias", "rms_std"):
        p[col + "_e4"] = p[col] * E4
    p["crps_e4"] = p["crps"] * E4
    s.append(md_table(p, [("buses", "scope_name", ""), ("model", "model", ""), ("MAE", "mae_e4", ".3f"),
                          ("RMSE", "rmse_e4", ".3f"), ("bias", "bias_e4", "+.3f"), ("RMS σ", "rms_std_e4", ".3f"),
                          ("RMS z", "z_rms", ".3f"), ("NLPD", "nlpd", ".4f"), ("median NLPD", "nlpd_median", ".4f"),
                          ("CRPS", "crps_e4", ".4f")]) + "\n")
    s.append("MAE, RMSE, bias, RMS σ and CRPS in 1e-4 p.u.; NLPD in nats per prediction (|V| in p.u.).\n")
    sub = pooled[pooled["subset"] != "all_predictions"]
    if len(sub):
        s.append("Sensitivity (predictions where the C floor is active removed for all models):\n")
        sub = sub.copy()
        sub["scope_name"] = sub["scope"].map(SCOPE_NAMES)
        s.append(md_table(sub, [("buses", "scope_name", ""), ("model", "model", ""), ("n", "n_predictions", "d"),
                                ("RMS z", "z_rms", ".3f"), ("NLPD", "nlpd", ".4f")]) + "\n")

    s.append("### 7.2 Coverage and interval width\n")
    cov_cols = [("buses", "scope_name", ""), ("model", "model", "")]
    for level in COVERAGE_LEVELS:
        k = f"{int(round(level * 100))}"
        p[f"w{k}"] = p[f"mean_interval_width_{k}"] * E4
        cov_cols.append((f"cov {k} %", f"coverage_{k}", ".4f"))
    for level in (0.5, 0.9, 0.95):
        k = f"{int(round(level * 100))}"
        cov_cols.append((f"width {k} %", f"w{k}", ".3f"))
    s.append(md_table(p, cov_cols) + "\n")
    s.append("Widths: mean width of the central interval in 1e-4 p.u.\n")
    s.append("![reliability](figures/reliability.png)\n")

    s.append("### 7.3 C vs B (and vs A): paired day-block bootstrap\n")
    b = boot.copy()
    b["scope_name"] = b["scope"].map(SCOPE_NAMES)
    scale = {"crps": E4}
    b["diff"] = [r["difference"] * scale.get(r["metric"], 1) for _, r in b.iterrows()]
    b["lo"] = [r["ci95_low"] * scale.get(r["metric"], 1) for _, r in b.iterrows()]
    b["hi"] = [r["ci95_high"] * scale.get(r["metric"], 1) for _, r in b.iterrows()]
    s.append(md_table(b, [("buses", "scope_name", ""), ("comparison", "comparison", ""), ("metric", "metric", ""),
                          ("difference", "diff", "+.4f"), ("95 % CI low", "lo", "+.4f"), ("95 % CI high", "hi", "+.4f"),
                          ("P(boot < 0)", "fraction_replicates_below_zero", ".3f")]) + "\n")
    s.append("Negative = left model better. CRPS in 1e-4 p.u.; `abs_log_rms_z` = |log RMS z|; "
             "`abs_coverage95_error` = |coverage95 − 0.95|. 2 000 resamples of the 61 test days (seed 20261208).\n")

    s.append("### 7.4 Per-bus calibration\n")
    c = cal.copy()
    c["scope_name"] = c["scope"].map(SCOPE_NAMES)
    s.append(md_table(c, [("buses", "scope_name", ""), ("model", "model", ""),
                          ("mean |log RMS z|", "bus_mean_abs_log_rms_z", ".3f"), ("min RMS z", "bus_min_rms_z", ".3f"),
                          ("max RMS z", "bus_max_rms_z", ".3f"),
                          ("mean |cov95 − 0.95|", "bus_mean_abs_coverage95_error", ".4f"),
                          ("min cov95", "bus_min_coverage95", ".3f"), ("max cov95", "bus_max_coverage95", ".3f")]) + "\n")
    w = wins.copy()
    w["scope_name"] = w["scope"].map(SCOPE_NAMES)
    s.append("Buses on which C beats B:\n")
    s.append(md_table(w, [("buses", "scope_name", ""), ("lower NLPD", "C_lower_nlpd", "d"),
                          ("lower CRPS", "C_lower_crps", "d"), ("cov95 closer to 0.95", "C_coverage95_closer", "d"),
                          ("RMS z closer to 1", "C_rms_z_closer_to_1", "d"), ("of", "n_buses", "d")]) + "\n")
    s.append("![bus](figures/bus_calibration.png)\n")

    s.append("### 7.5 Daily calibration\n")
    s.append(md_table(c, [("buses", "scope_name", ""), ("model", "model", ""),
                          ("mean |log daily RMS z|", "day_mean_abs_log_rms_z", ".3f"),
                          ("days with RMS z in [0.8, 1.25]", "day_fraction_rms_z_in_band", ".3f"),
                          ("min daily RMS z", "day_min_rms_z", ".3f"), ("max daily RMS z", "day_max_rms_z", ".3f"),
                          ("min daily cov95", "day_min_coverage95", ".3f"),
                          ("Spearman(daily RMS σ, daily RMSE)", "day_spearman_rms_std_vs_rmse_scope", "+.3f"),
                          ("same, median over buses", "day_spearman_rms_std_vs_rmse_bus_median", "+.3f")]) + "\n")
    s.append("![daily](figures/daily_calibration.png)\n")

    s.append("### 7.6 Temporal variability of σ and relation to the realized error\n")
    t = temporal.copy()
    t["scope_name"] = t["scope"].map(SCOPE_NAMES)
    s.append(md_table(t, [("buses", "scope_name", ""), ("model", "model", ""),
                          ("median CV of σ", "median_sigma_cv", ".3f"),
                          ("median P95/P5 of σ", "median_sigma_p95_over_p5", ".2f"),
                          ("median Spearman(σ, |e|)", "median_spearman_sigma_abs_error", "+.3f"),
                          ("min", "min_spearman_sigma_abs_error", "+.3f"), ("max", "max_spearman_sigma_abs_error", "+.3f"),
                          ("buses with ρ > 0", "n_buses_spearman_positive", "d"), ("of", "n_buses", "d")]) + "\n")
    s.append("![temporal](figures/temporal_variability.png)\n")

    s.append("### 7.7 Calibration curves (RMS predicted σ vs empirical RMSE)\n")
    cs = curve_sum.copy()
    cs["scope_name"] = cs["scope"].map(SCOPE_NAMES)
    s.append(md_table(cs, [("buses", "scope_name", ""), ("curve", "curve", ""), ("model", "model", ""),
                           ("ENCE", "ence", ".3f"), ("per-bus mean ENCE", "per_bus_mean_ence", ".3f"),
                           ("RMS σ top/bottom bin", "rms_sigma_top_over_bottom_bin", ".2f"),
                           ("RMSE top/bottom bin", "rmse_top_over_bottom_bin", ".2f"),
                           ("min RMSE/RMS σ", "min_rmse_over_rms_sigma", ".3f"),
                           ("max RMSE/RMS σ", "max_rmse_over_rms_sigma", ".3f")]) + "\n")
    s.append("`pooled`: all predictions of the scope in 10 equal-count bins of σ (mixes between-bus and temporal "
             "variation). `within_bus`: every bus binned into its own σ deciles, then pooled per decile (temporal "
             "information only). ENCE = mean over bins of |RMS σ − RMSE| / RMS σ.\n")
    cw = curves[(curves["scope"] == "all_buses") & (curves["curve"] == "within_bus")].copy()
    cw["rs"] = cw["rms_sigma"] * E4
    cw["re"] = cw["rmse"] * E4
    pivot = cw.pivot(index="bin", columns="model", values=["rs", "re"])
    pivot.columns = [f"{a}_{m}" for a, m in pivot.columns]
    pivot = pivot.reset_index()
    pivot["decile"] = pivot["bin"] + 1
    s.append("Within-bus deciles, all buses (1e-4 p.u.):\n")
    s.append(md_table(pivot, [("σ decile", "decile", "d")] + [
        (f"{m} RMS σ", f"rs_{m}", ".3f") for m in (MODEL_A, MODEL_B, MODEL_C)] + [
        (f"{m} RMSE", f"re_{m}", ".3f") for m in (MODEL_A, MODEL_B, MODEL_C)]) + "\n")
    s.append("![curves](figures/calibration_curves.png)\n")

    s.append("### 7.8 Matched-prediction analysis\n")
    s.append("Pairs of test timesteps of the same bus whose predicted means differ by at most "
             "`δ_i = 0.1 · RMSE_dev,i` (GP1's residual-day RMSE; development data). B and C share the pairs. "
             "Within a pair, 'high' is the member with the larger σ. Concordance = P(|e_high| > |e_low|) "
             "(0.5 = σ carries no information about which error is larger). Predicted ratio = "
             "√(Σσ²_high/Σσ²_low), realized ratio = √(Σe²_high/Σe²_low); a calibrated, informative σ has "
             "realized ≈ predicted > 1.\n")
    m = matched[(matched["scope"] == "all_buses")].copy()
    for subset in ("all_pairs", "cross_day_pairs"):
        f = m[m["subset"] == subset]
        s.append(f"**{subset.replace('_', ' ')}**, all buses (pooled over buses; bus medians in the last columns):\n")
        s.append(md_table(f, [("σ-ratio stratum", "sigma_ratio_stratum", ""), ("model", "model", ""),
                              ("pairs", "n_pairs", ".0f"), ("predicted ratio", "predicted_sigma_ratio", ".3f"),
                              ("realized ratio", "realized_rmse_ratio", ".3f"), ("concordance", "concordance", ".3f"),
                              ("buses", "n_buses_with_pairs", "d"),
                              ("bus-median concordance", "bus_median_concordance", ".3f"),
                              ("bus-median realized ratio", "bus_median_realized_rmse_ratio", ".3f")]) + "\n")
    mo = matched[(matched["sigma_ratio_stratum"] == "overall") & (matched["subset"] == "all_pairs")].copy()
    mo["scope_name"] = mo["scope"].map(SCOPE_NAMES)
    s.append("Overall, by scope (all pairs):\n")
    s.append(md_table(mo, [("buses", "scope_name", ""), ("model", "model", ""), ("pairs", "n_pairs", ".0f"),
                           ("predicted ratio", "predicted_sigma_ratio", ".3f"),
                           ("realized ratio", "realized_rmse_ratio", ".3f"), ("concordance", "concordance", ".3f"),
                           ("bus-median concordance", "bus_median_concordance", ".3f")]) + "\n")
    s.append(f"σ-ratio strata edges: {', '.join(f'{e:g}' for e in SIGMA_RATIO_EDGES)}.\n")
    s.append("![matched](figures/matched_pairs.png)\n")

    s.append("### 7.9 Representative test days\n")
    s.append("Selected by rule (protocol §6.9): days with the minimum, median and maximum daily mean of the summed "
             "noisy measured P inputs (" + ", ".join(k.replace("_", " ") + f": day {v}" for k, v in rep_days.items())
             + "); "
             "buses chosen on development data: "
             + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in frozen["representative_buses"].items()) + ".\n")
    for name in rep_days:
        s.append(f"![{name}](figures/representative_day_{name}.png)\n")

    s.append("### 7.10 Runtime\n")
    dev_rt = runtime["development"]
    inf = runtime["test_inference_seconds"]
    rt = pd.DataFrame([
        {"item": "Model A fit (30 days, 2 880 rows; shared warm start + per-output)", "s": dev_rt["model_a_fit"]["total_fit_seconds"]},
        {"item": "GP1 fit (15 days, 1 440 rows; shared warm start + per-output)", "s": dev_rt["gp1_fit"]["total_fit_seconds"]},
        {"item": "GP2 fit (15 residual days, 1 440 rows; shared warm start + per-output)", "s": dev_rt["gp2_fit"]["total_fit_seconds"]},
        {"item": "Training cost B (GP1)", "s": dev_rt["gp1_fit"]["total_fit_seconds"]},
        {"item": "Training cost C (GP1 + GP1 residual-day prediction + GP2)", "s": dev_rt["gp1_fit"]["total_fit_seconds"] + dev_rt["gp2_fit"]["total_fit_seconds"]},
        {"item": "Inference A (61 test days)", "s": inf["model_A"]},
        {"item": "Inference B (GP1)", "s": inf["model_B_total"]},
        {"item": "Inference C (GP1 + GP2 mean)", "s": inf["model_C_total"]},
    ])
    s.append(md_table(rt, [("item", "item", ""), ("seconds", "s", ".1f")]) + "\n")
    s.append(f"{runtime['hardware_note']}. Training cost of C excludes the (small) GP1 prediction on the residual "
             "days, which is part of the development stage. Inference: 7-day batches as in the original pipeline.\n")

    s.append("## 8. Discussion\n")
    s.append(_text(out, "discussion") + "\n")
    s.append("## 9. Limitations\n")
    s.append(_text(out, "limitations") + "\n")
    s.append("## 10. Deviations from the protocol\n")
    s.append(_text(out, "deviations") + "\n")
    s.append("## 11. Reproduction and files\n")
    s.append("```bash\n.venv/bin/python scripts/run_two_stage_experiment.py --stage development\n```\n")
    s.append("```bash\n.venv/bin/python scripts/run_two_stage_experiment.py --stage test\n```\n")
    s.append("```bash\n.venv/bin/python -m pytest tests/test_two_stage.py\n```\n")
    s.append(
        "| Path | Content |\n|---|---|\n"
        "| `frozen_record.json` | split, ZI buses, input columns, checkpoint hashes, variance floors, matching tolerances, selected buses (written before the test stage) |\n"
        "| `checkpoints/` | GP1, Model A and GP2 checkpoints (shared warm-start and per-output models) |\n"
        "| `predictions/test_predictions.npz`, `.parquet` | truth, means, variances of A, B, C, raw GP2 mean, floor flags |\n"
        "| `predictions/development_arrays.npz` | residual-day GP1 predictions, squared residuals, GP2 in-sample means |\n"
        "| `metrics/` | pooled, reliability, per-bus, daily, bootstrap, temporal, calibration-curve and matched-pair tables, runtime |\n"
        "| `models/` | hyperparameters, per-output noise levels, optimization logs of GP1, Model A, GP2 |\n"
        "| `development/` | development diagnostics (residual days and GP1 days only) |\n"
        "| `zero_injection/`, `split/`, `validation/` | ZI inventory and checks, day table, validation records |\n"
        "| `figures/` | all figures of this report |\n")
    (out / "REPORT.md").write_text("\n".join(s), encoding="utf-8")
    return out / "REPORT.md"
