"""Technical report for the post-hoc Student-t experiment, built from the exported files.

Also writes three descriptive diagnostics that were added after the test results had been seen (marked "post hoc"
in their file names and in the report). They change no parameter and no pre-registered result.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import evaluation as ev
from .config import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, COVERAGE_LEVELS, MODEL_LABELS, MODELS, REPRESENTATIVE_BUSES
from .distributions import build_models

POSTHOC_SEED = 20261209
POSTHOC_DRAWS = 20000
ABS_Z_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, np.inf))


def _json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _csv(out, name):
    return pd.read_csv(out / "metrics" / f"{name}.csv")


def _arrays(out, name):
    a = np.load(out / "inputs" / f"model_b_{name}.npz")
    return {k: a[k] for k in a.files}


# ---------------------------------------------------------------------------
# Post-hoc descriptive diagnostics (added after the test results were seen)
# ---------------------------------------------------------------------------


def posthoc_diagnostics(out):
    frozen = _json(out / "frozen_parameters.json")["parameters"]
    models = build_models(frozen["G_c"]["c"], frozen["T"]["nu"], frozen["T"]["k"])
    measured = _json(out / "inputs" / "provenance.json")["measured_buses"]
    rows, daily, moments = [], [], []
    for name in ("calibration", "test"):
        a = _arrays(out, name)
        sigma = np.sqrt(a["var"])
        z = (a["y"] - a["mu"]) / sigma
        masks = ev.scope_masks(a["bus_order"], measured)
        m = ev.moments_table(z, masks)
        m.insert(0, "day_set", name)
        moments.append(m)
        nlpd = {n: model.nlpd(a["y"], a["mu"], sigma) for n, model in models.items()}
        for lo, hi in ABS_Z_BINS:
            r = (np.abs(z) >= lo) & (np.abs(z) < hi)
            rows.append({"day_set": name, "abs_z_low": lo, "abs_z_high": hi, "share": float(r.mean()),
                         **{f"contribution_{a_}_minus_{b_}": float((nlpd[a_] - nlpd[b_])[r].sum() / z.size)
                            for a_, b_ in (("T", "G"), ("T", "G_c"), ("G_c", "G"))}})
        for day in np.unique(a["day"]):
            zz = z[a["day"] == day]
            daily.append({"day_set": name, "day_of_year": int(day), "rms_z": float(np.sqrt((zz ** 2).mean()))})
    pd.DataFrame(rows).to_csv(out / "metrics" / "posthoc_nlpd_contribution_by_abs_z.csv", index=False)
    pd.concat(moments).to_csv(out / "metrics" / "posthoc_standardized_residual_moments_by_day_set.csv", index=False)
    daily = pd.DataFrame(daily)
    daily.to_csv(out / "metrics" / "posthoc_daily_rms_z.csv", index=False)

    # How unusual is the calibration days' error scale for a set of 15 days? Draw 15 of the 61 test days.
    test_ms = daily.query("day_set == 'test'")["rms_z"].to_numpy() ** 2
    cal_rms = float(np.sqrt((daily.query("day_set == 'calibration'")["rms_z"].to_numpy() ** 2).mean()))
    rng = np.random.default_rng(POSTHOC_SEED)
    draws = np.sqrt(np.array([rng.choice(test_ms, 15, replace=False).mean() for _ in range(POSTHOC_DRAWS)]))
    sampling = {
        "description": "pooled RMS z of 15 days drawn without replacement from the 61 test days (equal day size)",
        "seed": POSTHOC_SEED, "draws": POSTHOC_DRAWS,
        "calibration_days_pooled_rms_z": cal_rms,
        "test_days_pooled_rms_z": float(np.sqrt(test_ms.mean())),
        "draws_percentiles_2_5_50_97_5": [float(v) for v in np.percentile(draws, [2.5, 50, 97.5])],
        "share_of_draws_at_or_below_calibration": float((draws <= cal_rms).mean()),
    }
    with open(out / "metrics" / "posthoc_scale_sampling.json", "w", encoding="utf-8") as file:
        json.dump(sampling, file, indent=2)
    return sampling


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _cell(value):
    return str(value).replace("|", "\\|")  # a literal pipe would split a markdown table cell


def _table(header, rows):
    lines = ["| " + " | ".join(_cell(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _pct(x, d=1):
    return f"{100 * x:.{d}f}"


def _ci(row, scale=1.0, d=4):
    return f"{scale * row['difference']:+.{d}f} [{scale * row['ci_low']:+.{d}f}, {scale * row['ci_high']:+.{d}f}]"


def _wins_by_subset(bus):
    out = {}
    measured = bus.drop_duplicates("bus").set_index("bus")["measured"]
    for subset, keep in (("all", measured.index), ("unmeasured", measured.index[~measured.to_numpy()]),
                         ("measured", measured.index[measured.to_numpy()])):
        for metric in ("nlpd", "crps_e4", "mace"):
            p = bus.pivot(index="bus", columns="model", values=metric).loc[keep]
            for other in ("G", "G_c"):
                out[(subset, metric, other)] = (int((p["T"] < p[other]).sum()), len(p))
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_report(out):
    sampling = posthoc_diagnostics(out)
    frozen = _json(out / "frozen_parameters.json")
    manifest = _json(out / "manifest.json")
    prov = _json(out / "inputs" / "provenance.json")
    checks = _json(out / "validation" / "test_checks.json")
    ranking = _json(out / "metrics" / "test_ranking_check.json")
    runtime = _json(out / "metrics" / "runtime.json")
    par = frozen["parameters"]
    c, nu, k, t_sd = par["G_c"]["c"], par["T"]["nu"], par["T"]["k"], par["T"]["predictive_sd_multiplier"]
    cv = frozen["cross_validation"]

    cal = _csv(out, "calibration_pooled")
    folds = _csv(out, "calibration_cv_folds")
    prof = _csv(out, "calibration_nu_profile")
    pooled = _csv(out, "test_pooled").set_index(["scope", "model"])
    boot = _csv(out, "test_bootstrap_differences").set_index(["scope", "comparison", "metric"])
    bus = _csv(out, "test_bus")
    daily = _csv(out, "test_daily")
    dwins = _csv(out, "test_daily_wins").set_index("comparison")
    tails = _csv(out, "test_tail_exceedance").query("scope == 'all_buses'")
    moments = _csv(out, "posthoc_standardized_residual_moments_by_day_set").set_index(["day_set", "scope"])
    contrib = _csv(out, "posthoc_nlpd_contribution_by_abs_z")
    daily_rms = _csv(out, "posthoc_daily_rms_z")
    pit = _csv(out, "test_pit").set_index(["scope", "model"])
    rel = _csv(out, "test_reliability").query("scope == 'all_buses'")
    consistency = pd.read_csv(out / "validation" / "source_model_b_consistency.csv")

    A = pooled.loc["all_buses"]
    b = lambda comp, metric, scope="all_buses": boot.loc[(scope, comp, metric)]  # noqa: E731
    bw = _wins_by_subset(bus)
    test_c = contrib.query("day_set == 'test'")
    tail_share = test_c.query("abs_z_low >= 3")["share"].sum()
    tail_gain = test_c.query("abs_z_low >= 3")["contribution_T_minus_G"].sum()
    core_gain = test_c.query("abs_z_low < 3")["contribution_T_minus_G"].sum()
    mo_cal, mo_test = moments.loc[("calibration", "all_buses")], moments.loc[("test", "all_buses")]
    mo_meas, mo_unmeas = moments.loc[("test", "measured")], moments.loc[("test", "unmeasured")]
    g_cov50 = daily.loc[daily["model"] == "G", "coverage_50"]
    d_med = daily.groupby("model")[["coverage_50", "coverage_99", "mace"]].median()
    rel_g = rel.query("model == 'G'")
    rel_t = rel.query("model == 'T'")
    cal_ho = cal[cal["evaluation"].str.contains("held out") & (cal["scope"] == "all_buses")].set_index("model")
    cal_in = cal[cal["evaluation"].str.contains("in sample") & (cal["scope"] == "all_buses")].set_index("model")
    t_rms_test = daily_rms.query("day_set == 'test'")["rms_z"]
    t_rms_cal = daily_rms.query("day_set == 'calibration'")["rms_z"]
    rms_by_day = daily_rms.query("day_set == 'test'").set_index("day_of_year")["rms_z"]
    hard_days = set(rms_by_day.index[rms_by_day > t_rms_cal.max()])
    g_cov99 = daily.loc[daily["model"] == "G"].set_index("day_of_year")["coverage_99"].sort_values()
    hard_overlap = len(hard_days & set(g_cov99.index[:len(hard_days)]))
    hard_sentence = (f"they are exactly the {len(hard_days)} days with the lowest daily 99 % coverage of G"
                     if hard_overlap == len(hard_days) else
                     f"{hard_overlap} of them are among the {len(hard_days)} days with the lowest daily 99 % "
                     f"coverage of G")
    width_ratio = {lv: A.loc["T", f"width_{ev.level_key(lv)}_e4"] / A.loc["G", f"width_{ev.level_key(lv)}_e4"]
                   for lv in COVERAGE_LEVELS}

    nlpd_ok = all(b(comp, "nlpd")["ci_high"] < 0 for comp in ("T - G", "T - G_c"))
    mace_ok = all(b(comp, "mace")["ci_high"] < 0 for comp in ("T - G", "T - G_c"))
    verdict = "met" if (nlpd_ok and mace_ok) else "not met"

    s = []
    add = s.append

    add("# Post-hoc Student-t predictive distribution for the 15-day GPR (winter |V|)\n")
    add(f"Branch `experiment/student-t-posthoc` · protocol `results/student_t_posthoc/PROTOCOL.md` "
        f"(SHA-256 `{frozen['protocol_sha256'][:12]}…`) · parameters frozen at commit "
        f"`{frozen['git']['git_commit'][:7]}` · test stage run at commit `{manifest['git']['git_commit'][:7]}`.\n")
    add("**Status: exploratory.** The 61 test days were examined in earlier experiments, and Model B's coverage "
        "pattern on them motivated this experiment (see Section 8).\n")

    # 1 -------------------------------------------------------------------
    add("## 1. Summary\n")
    add(f"- **Question.** Does a Student-t predictive distribution, built after training from the frozen GPR's "
        f"mean and standard deviation, improve the probabilistic predictions? A Gaussian with an optimized global "
        f"scale (G_c) separates the effect of the distribution's shape from the effect of rescaling.")
    add(f"- **Learned on the 15 calibration days.** G_c: c = {c:.4f}. T: ν = {nu:.3f}, scale multiplier "
        f"k = {k:.4f}, so the Student-t scale is {k:.3f}σ but its predictive SD is {t_sd:.4f}σ.")
    add(f"- **Accuracy is unchanged.** All three use the same mean: MAE {A.loc['G', 'mae_e4']:.4f}, "
        f"RMSE {A.loc['G', 'rmse_e4']:.4f} and bias {A.loc['G', 'bias_e4']:+.4f} (1e-4 p.u.) are identical; "
        f"this is checked.")
    add(f"- **NLPD improves, and the gain is from the shape.** T − G = {_ci(b('T - G', 'nlpd'))} nats and "
        f"T − G_c = {_ci(b('T - G_c', 'nlpd'))} nats (95 % day-block bootstrap). T is better on all 43 buses and "
        f"on {dwins.loc['T vs G', 'T_better_nlpd']}/61 days. Rescaling alone makes NLPD slightly worse: "
        f"G_c − G = {_ci(b('G_c - G', 'nlpd'))}.")
    add(f"- **The NLPD gain comes from the tail.** The {_pct(tail_share)} % of test predictions with |z| > 3 "
        f"contribute {tail_gain:+.4f} nats to the pooled T − G difference of "
        f"{b('T - G', 'nlpd')['difference']:+.4f}; the other {_pct(1 - tail_share)} % together contribute "
        f"{core_gain:+.4f} (post-hoc decomposition).")
    add(f"- **No CRPS effect.** T − G = {_ci(b('T - G', 'crps'))} × 1e-4 p.u. On the measured buses T is "
        f"slightly worse: {_ci(b('T - G', 'crps', 'measured'))}.")
    add(f"- **Coverage: better 99 % tail, worse central intervals.** At 99 %: T {_pct(A.loc['T', 'coverage_99'])} %, "
        f"G {_pct(A.loc['G', 'coverage_99'])} %. At 50 %: T {_pct(A.loc['T', 'coverage_50'])} %, "
        f"G {_pct(A.loc['G', 'coverage_50'])} %. MACE: T {A.loc['T', 'mace']:.4f}, G {A.loc['G', 'mace']:.4f}, "
        f"G_c {A.loc['G_c', 'mace']:.4f}; none of the differences is significant.")
    add(f"- **Verdict.** The pre-registered criterion \"T genuinely improves over both G and G_c\" is "
        f"**{verdict}**: the NLPD condition holds, the MACE condition does not.")
    add(f"- **Why.** The standardized test errors are larger and more heavy-tailed than on the calibration days: "
        f"RMS z {mo_test['rms_z']:.3f} vs {mo_cal['rms_z']:.3f}, excess kurtosis {mo_test['excess_kurtosis']:.2f} "
        f"vs {mo_cal['excess_kurtosis']:.2f}. T corrects the calibration-day shape, which on the test days removes "
        f"an error cancellation that had flattered G at the central levels (Section 7).")
    add(f"- **Ranking cannot change.** Both parameters are shared, so every model's SD is a constant times σ. "
        f"The ordering of uncertainties over time and buses is identical for G, G_c and T "
        f"(per-bus Spearman(SD, |error|) median {ranking['spearman_sd_abs_error_bus_median']:.3f}). "
        f"A shared post-hoc distribution cannot improve temporal uncertainty ranking.\n")

    # 2 -------------------------------------------------------------------
    add("## 2. Setup, reuse and verification\n")
    add(f"- Model B of `experiment/two-stage-residual-gp` (commit `{prov['source_commit'][:7]}`): the frozen "
        f"15-day GPR (GP1), shared RBF kernel (length scale {prov['gp1_hyperparameters']['length_scale']:.2f}) "
        f"with per-output learned White Noise. σ² is its raw predictive variance (latent variance + White Noise).")
    add("- Winter |V| at all 43 non-reference buses; 15 GP1 training days, 15 calibration days and 61 test days, "
        "listed in the protocol; original sensor placement (13 measured buses) and noise realizations; P/Q at "
        "buses 2, 15, 18 and 38 are exact zeros (verbatim `zero_injection.py` from `e902c52`).")
    add("- No GPR training, kernel optimization, GP2, feature search, Student-t likelihood training, or earlier "
        "calibration or heteroscedasticity method.\n")
    pc = prov["checks"]
    add("Integrity and compatibility checks (`inputs/provenance.json`, `validation/`), all passed:\n")
    add(_table(["check", "result"], [
        ["checkpoint SHA-256 = source frozen record; frozen record SHA-256 = source manifest",
         str(pc["checkpoint_hash_matches_frozen_record"] and pc["frozen_record_hash_matches_manifest"])],
        ["split, sensor placement, bus order, checkpoint targets identical to source",
         str(pc["split_identical"] and pc["sensor_placement_identical"] and pc["bus_order_identical"]
             and pc["checkpoint_targets_match_bus_order"])],
        ["zero-injection module verbatim; known-zero input columns exactly 0",
         str(pc["zero_injection_module_verbatim"] and pc["checkpoint_known_zero_columns_zero"])],
        ["calibration and test inputs rebuilt: columns, row order, targets bit-identical",
         str(all(pc[f"{s}_{x}"] for s in ("calibration", "test")
                 for x in ("input_columns_identical", "row_order_identical", "targets_bit_identical")))],
        ["checkpoint reproduces stored means and variances (max abs. / rel. difference)",
         f"{pc['test_predictions_reproduced']['max_abs_mean_diff_pu']:.1g} / "
         f"{pc['test_predictions_reproduced']['max_rel_var_diff']:.1g} (bit-identical)"],
        ["G reproduces the source Model B pooled metrics (rel. tol. 1e-9)",
         f"{bool(consistency['match'].all())} ({len(consistency)} values)"],
        ["means, MAE, RMSE, bias identical across G, G_c, T", str(checks["means_rmse_mae_identical"])],
    ]) + "\n")

    # 3 -------------------------------------------------------------------
    add("## 3. Method\n")
    add("With z = (y − μ)/σ, where μ and σ are the GPR predictive mean and SD (Rasmussen & Williams, 2006):\n")
    add(_table(["model", "predictive distribution", "scale", "predictive SD"], [
        ["G (original GPR)", "N(μ, σ²)", "σ", "σ"],
        ["G_c (rescaled Gaussian)", "N(μ, (cσ)²)", "cσ", "cσ"],
        ["T (post-hoc Student-t)", "t_ν(μ, (kσ)²)", "kσ", "kσ·√(ν/(ν−2))"],
    ]) + "\n")
    add("The location-scale Student-t density is\n")
    add("    p(y) = Γ((ν+1)/2) / [Γ(ν/2) √(νπ) kσ] · [1 + ((y−μ)/(kσ))² / ν]^(−(ν+1)/2)\n")
    add("- **Scale is not SD.** The scale kσ sets the width of the core. The SD, kσ·√(ν/(ν−2)), exists only for "
        "ν > 2 and exceeds the scale because of the heavy tails. Here the scale is "
        f"{k:.3f}σ and the SD {t_sd:.3f}σ: T is narrower than G in the core and wider in the tails. Its central "
        f"interval half-width is t_ν quantile × kσ (for example {width_ratio[0.5]:.3f}× G's width at 50 % and "
        f"{width_ratio[0.99]:.3f}× at 99 %).")
    add("- **Interpretation.** The Student-t is a Gaussian scale mixture: y | λ ~ N(μ, k²σ²/λ) with "
        "λ ~ Gamma(ν/2, rate ν/2) (Andrews & Mallows, 1974). It treats σ as correct only up to a random factor, "
        "which produces occasional large errors. This is the robust-regression motivation (Lange, Little & Taylor, "
        "1989) and the Student-t likelihood of robust GPs (Vanhatalo, Jylänki & Vehtari, 2009; Jylänki, "
        "Vanhatalo & Vehtari, 2011). Here it is used only as a post-hoc predictive distribution, not as a training "
        "likelihood; the GPR is unchanged.")
    add("- **Estimation (calibration days only, 61 920 predictions, all buses pooled, equal weights).** "
        "c² = mean(z²), the minimizer of the mean Gaussian NLPD. (ν, k) minimize the mean Student-t NLPD, "
        "mean[−log f_ν(z/k) + log k] + const, with L-BFGS-B over (log(ν−2), log k), an analytic gradient, "
        "bounds ν ∈ [2.001, 1000] and k ∈ [0.01, 100], and start ν = 8, k = 1. A profile over ν (k re-optimized) "
        "checks that the optimum is global. This is variance recalibration by likelihood on a held-out set "
        "(cf. Levi et al., 2022), extended by one shape parameter.")
    add("- **Cross-validation.** Leave one calibration day out (15 folds); it assesses generalization and does not "
        "select a model. The final parameters are fitted on all 15 days.")
    add("- **Scores.** NLPD; CRPS, with the closed form for the Student-t of Jordan, Krüger & Lerch (2019), "
        "checked against numerical integration in the unit tests; central-interval coverage and width (Gaussian "
        "95 % multiplier 1.96, as in the repository); MACE = mean |coverage − nominal| over 50/80/90/95/99 %. "
        "NLPD and CRPS are proper scoring rules (Gneiting & Raftery, 2007); calibration is assessed with PIT and "
        "reliability diagrams (Gneiting, Balabdaoui & Raftery, 2007; Kuleshov, Fenner & Ermon, 2018).")
    add(f"- **Uncertainty of differences.** Paired day-block bootstrap over the 61 test days "
        f"({BOOTSTRAP_REPLICATES} replicates, seed {BOOTSTRAP_SEED}), 95 % percentile intervals.\n")

    # 4 -------------------------------------------------------------------
    add("## 4. Calibration stage (calibration days only)\n")
    fit = frozen["student_t_fit"]
    add(_table(["model", "family", "scale multiplier", "ν", "predictive SD multiplier"], [
        ["G", "Gaussian", "1", "–", "1"],
        ["G_c", "Gaussian", f"{c:.4f}", "–", f"{c:.4f}"],
        ["T", "Student-t", f"{k:.4f}", f"{nu:.3f}", f"{t_sd:.4f}"],
    ]) + "\n")
    add(f"The fit converged in {fit['n_iterations']} iterations (gradient norm {fit['gradient_norm']:.1e}, no "
        f"bound active). On the ν profile no grid point beats the optimum; the profile is flat near the optimum "
        f"(ν = 5–10 within {prof.query('nu >= 5 and nu <= 10')['objective_minus_optimum'].max():.4f} nats) and "
        f"rises towards both ν → 2 and the Gaussian limit "
        f"(+{prof['objective_minus_optimum'].iloc[-1]:.4f} nats at ν = {prof['nu'].iloc[-1]:g}).\n")
    rows = []
    for label, frame in (("held out (LODO CV)", cal_ho), ("in sample (final)", cal_in)):
        for m in MODELS:
            r = frame.loc[m]
            rows.append([label, m, f"{r['nlpd']:.4f}", f"{r['crps_e4']:.4f}", _pct(r["coverage_50"]),
                         _pct(r["coverage_99"]), f"{r['mace']:.4f}", f"{r['rms_error_over_sd']:.3f}"])
    add(_table(["calibration days", "model", "NLPD", "CRPS (1e-4)", "cov. 50 %", "cov. 99 %", "MACE",
                "RMS e/SD"], rows) + "\n")
    add(f"Held out, T beats G and G_c in NLPD on {cv['days_T_better_than_G_nlpd']} and "
        f"{cv['days_T_better_than_G_c_nlpd']} of 15 days (losses against G_c on days "
        f"{', '.join(str(d) for d in folds.loc[folds['nlpd_T'] >= folds['nlpd_G_c'], 'held_out_day'])}). Fold "
        f"parameters are stable: ν {cv['nu_range'][0]:.2f}–{cv['nu_range'][1]:.2f}, k "
        f"{cv['k_range'][0]:.3f}–{cv['k_range'][1]:.3f}, c {cv['c_range'][0]:.3f}–{cv['c_range'][1]:.3f}. On these "
        f"days G shows a pure shape error (over-coverage at 50 %, under-coverage at 99 %, RMS e/SD ≈ 1), and T "
        f"removes it (held-out MACE {cal_ho.loc['T', 'mace']:.4f} vs {cal_ho.loc['G', 'mace']:.4f}).\n")
    add("![calibration stage](figures/calibration_stage.png)\n")

    # 5 -------------------------------------------------------------------
    add("## 5. Test results (61 days, 5 856 timesteps × 43 buses)\n")
    add("### 5.1 Pooled scores, coverage and widths (all 43 buses)\n")
    add(_table(["model", "NLPD", "median NLPD", "CRPS (1e-4)", "RMS e/SD", "MACE", "MAE (1e-4)", "RMSE (1e-4)"],
               [[MODEL_LABELS[m], f"{A.loc[m, 'nlpd']:.4f}", f"{A.loc[m, 'nlpd_median']:.4f}",
                 f"{A.loc[m, 'crps_e4']:.4f}", f"{A.loc[m, 'rms_error_over_sd']:.3f}", f"{A.loc[m, 'mace']:.4f}",
                 f"{A.loc[m, 'mae_e4']:.4f}", f"{A.loc[m, 'rmse_e4']:.4f}"] for m in MODELS]) + "\n")
    add(_table(["model"] + [f"cov. {_pct(lv, 0)} %" for lv in COVERAGE_LEVELS]
               + [f"width {_pct(lv, 0)} % (1e-4)" for lv in COVERAGE_LEVELS],
               [[m] + [_pct(A.loc[m, f"coverage_{ev.level_key(lv)}"]) for lv in COVERAGE_LEVELS]
                + [f"{A.loc[m, f'width_{ev.level_key(lv)}_e4']:.2f}" for lv in COVERAGE_LEVELS]
                for m in MODELS]) + "\n")

    add("### 5.2 Paired differences (95 % day-block bootstrap intervals)\n")
    rows = []
    for scope in ("all_buses", "unmeasured", "measured"):
        for comp in ("T - G", "T - G_c", "G_c - G"):
            rows.append([scope.replace("_", " "), comp, _ci(b(comp, "nlpd", scope)),
                         _ci(b(comp, "crps", scope)), _ci(b(comp, "mace", scope))])
    add(_table(["scope", "difference", "NLPD (nats)", "CRPS (1e-4 p.u.)", "MACE"], rows) + "\n")
    add("Negative = first model better. T − G_c is the shape effect; G_c − G is the rescaling effect.\n")

    add("### 5.3 Measured and unmeasured buses\n")
    rows = []
    for scope in ("unmeasured", "measured"):
        for m in MODELS:
            r = pooled.loc[(scope, m)]
            rows.append([scope, m, f"{r['nlpd']:.4f}", f"{r['nlpd_median']:.4f}", f"{r['crps_e4']:.4f}",
                         _pct(r["coverage_50"]), _pct(r["coverage_95"]), _pct(r["coverage_99"]), f"{r['mace']:.4f}"])
    add(_table(["scope", "model", "NLPD", "median NLPD", "CRPS (1e-4)", "cov. 50 %", "cov. 95 %", "cov. 99 %",
                "MACE"], rows) + "\n")
    add(f"The shape effect on NLPD is larger on the unmeasured buses ({b('T - G_c', 'nlpd', 'unmeasured')['difference']:+.4f}) "
        f"than on the measured buses ({b('T - G_c', 'nlpd', 'measured')['difference']:+.4f}). On the measured buses "
        f"T has a worse median NLPD, a significantly worse CRPS and the largest MACE. Their standardized errors "
        f"are slightly larger (RMS z {mo_meas['rms_z']:.3f} vs {mo_unmeas['rms_z']:.3f}) and less heavy-tailed "
        f"(excess kurtosis {mo_meas['excess_kurtosis']:.2f} vs {mo_unmeas['excess_kurtosis']:.2f}), so T's "
        f"narrower core costs more there and its heavier tails gain less.\n")

    add("### 5.4 Per-bus and daily calibration\n")
    rows = []
    for subset in ("all", "unmeasured", "measured"):
        for other in ("G", "G_c"):
            n = bw[(subset, "nlpd", other)][1]
            rows.append([f"buses: {subset}", f"T vs {other}"]
                        + [f"{bw[(subset, mt, other)][0]}/{n}" for mt in ("nlpd", "crps_e4", "mace")])
    for other in ("G", "G_c"):
        r = dwins.loc[f"T vs {other}"]
        rows.append(["days", f"T vs {other}", f"{r['T_better_nlpd']}/61", f"{r['T_better_crps_e4']}/61",
                     f"{r['T_better_mace']}/61"])
    add(_table(["units", "comparison", "T better: NLPD", "T better: CRPS", "T better: MACE"], rows) + "\n")
    add(f"Daily medians (all buses): coverage 50 % — G {_pct(d_med.loc['G', 'coverage_50'])} %, "
        f"T {_pct(d_med.loc['T', 'coverage_50'])} %; coverage 99 % — G {_pct(d_med.loc['G', 'coverage_99'])} %, "
        f"T {_pct(d_med.loc['T', 'coverage_99'])} %; MACE — G {d_med.loc['G', 'mace']:.4f}, "
        f"T {d_med.loc['T', 'mace']:.4f}. Daily coverage at 50 % ranges from "
        f"{_pct(g_cov50.min())} to {_pct(g_cov50.max())} % for G across days, far more than the "
        f"differences between models; this day-to-day variation is what a shared post-hoc distribution cannot "
        f"remove.\n")
    add("![per-bus results](figures/bus_calibration.png)\n")
    add("![daily results](figures/daily_calibration.png)\n")

    add("### 5.5 Standardized residuals and tails\n")
    add(_table(["day set", "mean z", "RMS z", "skewness", "excess kurtosis", "bus-median excess kurtosis",
                "max |z|"],
               [[name, f"{r['mean_z']:+.3f}", f"{r['rms_z']:.3f}", f"{r['skewness']:+.2f}",
                 f"{r['excess_kurtosis']:.2f}", f"{r['bus_median_excess_kurtosis']:.2f}", f"{r['max_abs_z']:.1f}"]
                for name, r in (("calibration (15 days)", mo_cal), ("test (61 days)", mo_test))]) + "\n")
    add(_table(["q", "observed P(|z| > q)", "G", "G_c", "T", "observed / T"],
               [[f"{r['threshold']:g}", f"{r['observed']:.5f}", f"{r['predicted_G']:.2e}",
                 f"{r['predicted_G_c']:.2e}", f"{r['predicted_T']:.5f}", f"{r['observed_over_predicted_T']:.2f}"]
                for _, r in tails.iterrows()]) + "\n")
    add(f"T predicts the tail far better than either Gaussian (at |z| > 4: {tails.iloc[3]['observed_over_predicted_G']:.0f}× "
        f"under-predicted by G, {tails.iloc[3]['observed_over_predicted_T']:.1f}× by T), but the test tails are "
        f"heavier and more negatively skewed than ν = {nu:.1f} implies. PIT mean absolute deviation from uniform "
        f"(20 bins): G {pit.loc[('all_buses', 'G'), 'mean_abs_dev_from_uniform']:.4f}, "
        f"G_c {pit.loc[('all_buses', 'G_c'), 'mean_abs_dev_from_uniform']:.4f}, "
        f"T {pit.loc[('all_buses', 'T'), 'mean_abs_dev_from_uniform']:.4f}; the lowest PIT bin holds "
        f"{_pct(pit.loc[('all_buses', 'T'), 'lowest_bin'])} % for T (5 % expected), reflecting the negative "
        f"skew (truth below the mean).\n")
    add("NLPD contribution by |z| on the test days (post hoc, descriptive; contributions sum to the pooled "
        "difference):\n")
    add(_table(["|z| range", "share of predictions", "T − G", "T − G_c", "G_c − G"],
               [[f"[{r['abs_z_low']:g}, {r['abs_z_high']:g})", f"{_pct(r['share'], 2)} %",
                 f"{r['contribution_T_minus_G']:+.4f}", f"{r['contribution_T_minus_G_c']:+.4f}",
                 f"{r['contribution_G_c_minus_G']:+.4f}"] for _, r in test_c.iterrows()]) + "\n")
    add("![tails](figures/tails.png)\n")
    add("![PIT](figures/pit.png)\n")

    add("### 5.6 Reliability\n")
    add(f"G over-covers central intervals by up to {_pct(rel_g['error'].max())} points (levels below 0.85) and "
        f"under-covers the outer ones (down to {_pct(rel_g['error'].min())} points): an S-shaped shape error. T "
        f"under-covers at every level, by {_pct(-rel_t['error'].max())} to {_pct(-rel_t['error'].min())} points, "
        f"largest in the middle. This is what a too-small scale produces; the remaining shape mismatch is in the "
        f"far tail (Section 5.5). G_c moves G slightly down at all levels.\n")
    add("![reliability](figures/reliability.png)\n")

    add("### 5.7 Ranking\n")
    add(f"Every model's SD is a constant times σ (G 1, G_c {ranking['sd_factor']['G_c']:.4f}, "
        f"T {ranking['sd_factor']['T']:.4f}; checked to 1e-12), and so is every interval half-width. Per-bus "
        f"Spearman(SD, |error|): median {ranking['spearman_sd_abs_error_bus_median']:.3f}, range "
        f"{ranking['spearman_sd_abs_error_bus_min']:.3f}–{ranking['spearman_sd_abs_error_bus_max']:.3f}, identical "
        f"for all three. The GPR's σ ranks the size of its errors over time only weakly, and no shared post-hoc "
        f"distribution can change that ranking or make the uncertainty more input-dependent.\n")

    add("### 5.8 Representative days\n")
    add(f"Days of minimum, median and maximum summed measured P (days "
        f"{', '.join(str(v) for v in manifest['representative_days'].values())}), buses "
        f"{', '.join(f'{v} ({r})' for r, v in REPRESENTATIVE_BUSES.items())}. The mean is shared; T's bands "
        f"(filled) are narrower than G's (lines) at 50 % and wider at 99 %. Buses 39 and 40 have almost identical "
        f"voltage traces and errors.\n")
    for label in ("min_load", "median_load", "max_load"):
        add(f"![{label.replace('_', ' ')}](figures/representative_day_{label}.png)\n")

    add("### 5.9 Runtime\n")
    add(f"Artifact verification {runtime['calibration_artifact_verification']:.1f} s (rebuilds inputs and re-runs "
        f"the checkpoint), final fit {runtime['calibration_final_fit']:.3f} s, 15-fold CV "
        f"{runtime['calibration_cross_validation_15_folds']:.2f} s, test evaluation including bootstrap "
        f"{runtime['test_evaluation_seconds_total']:.2f} s; {runtime['hardware_note']}.\n")

    # 6 -------------------------------------------------------------------
    add("## 6. Assessment against the pre-registered criteria\n")
    add(_table(["condition (all 43 buses pooled)", "T − G", "T − G_c", "met"], [
        ["NLPD lower, 95 % interval below 0", _ci(b("T - G", "nlpd")), _ci(b("T - G_c", "nlpd")),
         "yes" if nlpd_ok else "no"],
        ["MACE lower, 95 % interval below 0", _ci(b("T - G", "mace")), _ci(b("T - G_c", "mace")),
         "yes" if mace_ok else "no"],
        ["CRPS (secondary)", _ci(b("T - G", "crps")), _ci(b("T - G_c", "crps")), "no CRPS effect"],
    ]) + "\n")
    add(f"**\"T genuinely improves over both G and G_c\": {verdict}.** Changing the shape improves the "
        f"likelihood of the observations robustly and beyond what rescaling achieves (rescaling alone is "
        f"slightly harmful). It does not improve interval calibration across levels or CRPS. The MACE intervals "
        f"are wide (about ±0.014) because coverage varies strongly from day to day.\n")

    # 7 -------------------------------------------------------------------
    add("## 7. Discussion\n")
    add(f"**What T fixes.** On the calibration days G's error is a shape error: its standardized errors have "
        f"the right size (RMS z {mo_cal['rms_z']:.3f}) but heavy tails (excess kurtosis "
        f"{mo_cal['excess_kurtosis']:.2f}), so G is too wide in the core and too narrow in the tails. T, with "
        f"ν ≈ {nu:.1f}, fits this shape. Held out on calibration days its coverage is close to nominal at every "
        f"level. On the test days it still predicts the tails much better and gives better NLPD on every bus.\n")
    add(f"**Why coverage does not improve on the test days.** The test errors are about "
        f"{_pct(mo_test['rms_z'] / mo_cal['rms_z'] - 1, 0)} % larger relative to σ (RMS z {mo_test['rms_z']:.3f} vs "
        f"{mo_cal['rms_z']:.3f}), and this pushes every coverage down. For G this shift partly cancels its shape "
        f"error at the central levels: its over-coverage at 50 % shrinks from "
        f"{_pct(cal_in.loc['G', 'coverage_50'] - 0.5)} to {_pct(A.loc['G', 'coverage_50'] - 0.5)} points. T has "
        f"no shape error to cancel, so the shift appears in full as under-coverage at all levels. MACE averages "
        f"absolute coverage errors over five levels and rewards this cancellation; NLPD, PIT and the tail "
        f"exceedances, which look at the whole distribution, favour T. Neither model is calibrated on the test "
        f"days: G has the wrong shape, T the wrong scale.\n")
    add(f"**Where the scale shift comes from (post hoc, descriptive).** The median daily RMS z is similar on the "
        f"two day sets ({np.median(t_rms_cal):.3f} calibration, {np.median(t_rms_test):.3f} test). The difference "
        f"comes from a group of difficult test days with daily RMS z up to {t_rms_test.max():.2f} (the calibration "
        f"maximum is {t_rms_cal.max():.2f}); {hard_sentence}. "
        f"Drawing 15 of the 61 test days at random gives a pooled RMS z between "
        f"{sampling['draws_percentiles_2_5_50_97_5'][0]:.3f} and {sampling['draws_percentiles_2_5_50_97_5'][2]:.3f} "
        f"(95 %); the calibration value {sampling['calibration_days_pooled_rms_z']:.3f} lies at the "
        f"{_pct(sampling['share_of_draws_at_or_below_calibration'], 0)}th percentile. So 15 calibration days "
        f"determine a global scale only to roughly ±10 %. The leave-one-day-out CV could not reveal this, because "
        f"it only resamples the calibration days, and none of them is as difficult as the "
        f"{len(hard_days)} test days with daily RMS z above {t_rms_cal.max():.2f} "
        f"({', '.join(str(d) for d in sorted(hard_days))}).\n")
    add(f"**What remains.** The test tails are heavier than ν = {nu:.1f} (observed/predicted exceedance "
        f"{tails.iloc[2]['observed_over_predicted_T']:.1f} at |z| > 3, {tails.iloc[4]['observed_over_predicted_T']:.1f} "
        f"at |z| > 5) and negatively skewed, which a symmetric distribution cannot represent. The large errors "
        f"cluster on particular days, and σ ranks errors only weakly (Spearman ≈ "
        f"{ranking['spearman_sd_abs_error_bus_median']:.2f}). Both are input- and time-dependent problems. A "
        f"shared post-hoc distribution changes the marginal shape of the predictive distribution; it cannot tell "
        f"difficult timesteps from easy ones.\n")
    add("**Practical reading.** If the uncertainty is used through the likelihood (for example as weights or for "
        "bad-data detection), T is the better predictive distribution: about 0.04 nats per prediction, consistent "
        "across buses and days, and much more realistic tail probabilities. If it is used through central intervals "
        "at fixed levels, T is not better than G on these test days. The post-hoc step costs nothing to apply and "
        "leaves the GPR, its mean and its error ranking untouched.\n")

    # 8 -------------------------------------------------------------------
    add("## 8. Limitations and deviations\n")
    add("- **Exploratory.** The test days were examined before, including Model B's coverage pattern, which "
        "motivated the experiment. Before the protocol, an exploratory fit of a Student-t on the same 15 "
        "calibration days (ν ≈ 7.3, scale ≈ 0.83, ≈ 0.02 nats with a 2-fold day split) was also run; the protocol "
        "discloses it. The results are therefore not a confirmatory test.")
    add("- **No method deviation.** Parameters, levels, metrics and criteria are those of the protocol; nothing "
        "was changed after the test results were seen.")
    add("- **Order of work.** The test metrics were computed first (presentation disabled). The figure and report "
        "code was written afterwards, with the test numbers known; it reads only the exported files. Two figure "
        "legends were moved after inspection because they overlapped data.")
    add("- **Post-hoc additions** (descriptive, outside the protocol, no effect on any parameter or criterion): "
        "the NLPD decomposition by |z|, the moments of z by day set, the daily RMS z and the 15-day resampling "
        "(`metrics/posthoc_*`).")
    add("- **Scope.** One season, one network, one GPR (Model B), one split; 15 calibration days. Day-block "
        "bootstrap intervals treat days as exchangeable and ignore the dependence between neighbouring days.")
    add("- **References cited from knowledge** (not re-checked online in this session): Gneiting & Raftery 2007; "
        "Gneiting, Balabdaoui & Raftery 2007; Lange, Little & Taylor 1989; Kuleshov, Fenner & Ermon 2018.\n")

    # 9 -------------------------------------------------------------------
    add("## 9. Reproduction and files\n")
    add("```bash\nPYTHONPATH=src python scripts/run_student_t_experiment.py --stage calibration\n"
        "PYTHONPATH=src python scripts/run_student_t_experiment.py --stage test\n"
        "PYTHONPATH=src python scripts/run_student_t_experiment.py --stage report\n```\n")
    add("- Code: `src/gpr_calibration/student_t/` (`artifacts.py` import and checks, `distributions.py` "
        "densities, CRPS and fitting, `evaluation.py` metrics and bootstrap, `pipeline.py` stages, `figures.py`, "
        "`report.py`); tests: `tests/test_student_t.py`.")
    add("- `PROTOCOL.md` (parent directory), `frozen_parameters.json` (parameters, fit diagnostics, CV summary, "
        "hashes), `manifest.json`.")
    add("- `inputs/`: verified checkpoint copy, extracted Model B arrays, provenance and source records.")
    add("- `metrics/`: `calibration_*` (calibration stage), `test_*` (pre-registered test metrics), `posthoc_*` "
        "(descriptive additions).")
    add("- `validation/`: artifact checks, test checks, consistency with the source Model B metrics.")
    add("- `figures/`: reliability, PIT, tails, per-bus, daily, representative days, calibration stage.\n")

    add("## References\n")
    for ref in (
        "Andrews, D. F. & Mallows, C. L. (1974). Scale mixtures of normal distributions. *JRSS B*, 36(1), 99–102.",
        "Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. "
        "*JASA*, 102(477), 359–378.",
        "Gneiting, T., Balabdaoui, F. & Raftery, A. E. (2007). Probabilistic forecasts, calibration and "
        "sharpness. *JRSS B*, 69(2), 243–268.",
        "Jordan, A., Krüger, F. & Lerch, S. (2019). Evaluating probabilistic forecasts with scoringRules. "
        "*Journal of Statistical Software*, 90(12). doi:10.18637/jss.v090.i12",
        "Jylänki, P., Vanhatalo, J. & Vehtari, A. (2011). Robust Gaussian process regression with a Student-t "
        "likelihood. *JMLR*, 12, 3227–3257.",
        "Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated "
        "regression. *ICML*, PMLR 80.",
        "Lange, K. L., Little, R. J. A. & Taylor, J. M. G. (1989). Robust statistical modeling using the t "
        "distribution. *JASA*, 84(408), 881–896.",
        "Levi, D., Gispan, L., Giladi, N. & Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction "
        "in regression tasks. *Sensors*, 22(15), 5540.",
        "Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.",
        "Vanhatalo, J., Jylänki, P. & Vehtari, A. (2009). Gaussian process regression with Student-t likelihood. "
        "*NeurIPS* 22.",
    ):
        add(f"- {ref}")

    path = out / "REPORT.md"
    path.write_text("\n".join(s) + "\n", encoding="utf-8")
    return path
