"""Winter heteroscedasticity experiment, end to end (|V| only).

1. Data and zero-injection treatment; two frozen per-output-noise GPs on the
   25 training days (original inputs = historical A0; ZI inputs = base of A/B/C).
2. Variance-model development on the 5 held-out days only (``selection``);
   the selected specification is written to ``selection/frozen_specification.json``
   *before* any test day is scored, and the test stage reads it back from there.
3. Refit on all 5 days; residual variances for the variance-model and test days.
4. Evaluation on the 61 test days; residual-variance magnitudes; diagnostics.
5. Post-hoc data-sufficiency diagnostic (cross-fitted on test days, never used
   for any choice); figures, dashboard, report tables, manifest.

Results go to ``results/heteroscedastic/<season>/``; nothing of the original
calibration pilot is read for modelling or overwritten.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from ..config import NETWORK, RESULTS_ROOT
from ..dataset import UNITS
from ..provenance import git_state, package_versions, write_json
from .. import pipeline as base_pipeline
from . import evaluation as ev
from . import gp_stage
from . import selection as sel
from . import variance_model as vm

RESULT_FORMAT_VERSION = "gpr_calibration_heteroscedastic_v1"
A0 = "A0_homoscedastic_original_inputs"
A = "A_homoscedastic"
B = "B_heteroscedastic"
C = "C_constant_refit"
S_DIRECT = "S1_B_with_direct_intercept"
S_CVBEST = "S2_cv_best_specification"
S_UNCLIPPED = "S3_B_without_feature_clipping"
PRIMARY = (A0, A, B, C)
PAIRS = ((B, A), (C, A), (B, C), (A, A0))
CONFIG_DESCRIPTIONS = {
    A0: "Original 39 inputs (historical pilot GP, retrained identically), constant learned w_i",
    A: "Zero-injection inputs, constant learned w_i (homoscedastic GP)",
    B: "Zero-injection inputs, input-dependent w_i(x) selected by LODO CV on the 5 variance-model days",
    C: "Zero-injection inputs, constant w_i re-estimated by Gaussian ML on the 5 variance-model days (diagnostic control)",
    S_DIRECT: "Sensitivity: B's features and structure with an unpenalized (direct) intercept",
    S_CVBEST: "Sensitivity: the specification with the best mean LODO NLPD (before the one-SE rule)",
    S_UNCLIPPED: "Sensitivity: B without clipping the features to the variance-model range",
}


def results_directory(season, root=RESULTS_ROOT):
    return Path(root) / "heteroscedastic" / season


def _spec_hash(spec_dict):
    return hashlib.sha256(json.dumps(spec_dict, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _spec_from_dict(d):
    lam = d["lam_int"]
    lam = math.inf if (isinstance(lam, str) and lam.lower() in ("inf", "infinity")) or (isinstance(lam, float) and math.isinf(lam)) else float(lam)
    return vm.VarianceSpec(tuple(d["features"]), d["structure"], lam, float(d["lam_shared"]), float(d["lam_dev"]),
                           bool(d.get("clip", True)))


def run(season="winter", results_root=RESULTS_ROOT, reuse_checkpoints=False, verbose=True, presentation=True):
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()
    out = results_directory(season, results_root)
    for sub in ("split", "zero_injection", "inputs", "models", "features", "selection", "variance_model",
                "metrics", "residual_variance", "representativeness", "predictions", "post_hoc", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ stage 1
    base_pipeline.REUSE_CHECKPOINTS = bool(reuse_checkpoints)
    ctx = gp_stage.build_data(season, log)
    gps = gp_stage.fit_and_predict(ctx, season, log)
    gp_stage.save_stage(ctx, gps, season)
    layout, split, zi = ctx["layout"], ctx["split"], ctx["zi_buses"]
    targets = layout["target_buses"]
    names = layout["bus_names"]

    days_frame = ctx["days"].copy()
    days_frame["role_in_this_experiment"] = days_frame["role"].map(
        {"train": "gp_training", "calibration": "variance_model_development", "test": "independent_test"})
    days_frame.to_csv(out / "split" / "days.csv", index=False)

    zi_table = ctx["zi_table"].copy()
    zi_table["measured_flag"] = zi_table["bus"].isin(layout["measured_buses"])
    zi_table.to_csv(out / "zero_injection" / "bus_inventory.csv", index=False)
    write_json(out / "zero_injection" / "verification.json", {
        "zero_injection_buses": [{"bus": b, "simbench_name": names[b], "measured": b in set(layout["measured_buses"])}
                                 for b in zi],
        "powerflow_check": ctx["zi_check"],
        "identification_rule": "no in-service injecting element (load, sgen, gen, storage, shunt, motor, asymmetric "
                               "load/sgen, ward, xward, svc, ssc, vsc, ext_grid, dcline), not fused by a closed "
                               "bus-bus switch with such a bus, not a reference bus; values are never used",
    })
    ctx["input_roles"].to_csv(out / "inputs" / "input_columns_zi.csv", index=False)
    gps["zi_inputs"]["scaler_check"].to_csv(out / "inputs" / "scaler_known_zero_columns.csv", index=False)
    train_x = gps["zi_inputs"]["model"].model.train_x.numpy()
    zi_positions = [gps["zi_inputs"]["input_columns"].index(c)
                    for c in ctx["input_roles"].loc[ctx["input_roles"]["role"] == "known_zero_injection", "column"]]
    if not (train_x[:, zi_positions] == 0.0).all():
        raise RuntimeError("Scaled known-zero columns are not exactly zero.")
    n_noisy = int((ctx["input_roles"]["role"] == "physical_measurement").sum())
    write_json(out / "inputs" / "input_dimensionality.json", {
        "original_inputs": {"n_columns": len(gps["original_inputs"]["input_columns"]),
                            "columns": gps["original_inputs"]["input_columns"],
                            "noise_only_columns": [f"bus_{b}_{q}" for b in zi if b in set(layout["measured_buses"])
                                                   for q in ("p_mw", "q_mvar")],
                            "note": "P/Q of measured ZI buses: exact zero plus N(0, (1e-6)^2) measurement noise; "
                                    "the StandardScaler gives them unit variance"},
        "zi_inputs": {"n_columns": len(gps["zi_inputs"]["input_columns"]), "n_physical_measurements": n_noisy,
                      "n_known_zero_injection": len(zi_positions), "columns": gps["zi_inputs"]["input_columns"],
                      "effective_rbf_dimension": n_noisy,
                      "note": "known-zero columns are exactly 0 after scaling (mean 0, var 0, scale 1) and add 0 to "
                              "every squared distance of the isotropic RBF kernel"},
    })
    hyper_rows, noise_rows = [], []
    for variant, res in gps.items():
        summary = res["kernel_summary"].copy()
        summary.insert(0, "gp_variant", variant)
        summary["n_inputs"] = len(res["input_columns"])
        hyper_rows.append(summary)
        table = res["noise_table"].copy()
        table.insert(0, "bus", targets)
        table.insert(0, "gp_variant", variant)
        table["simbench_name"] = [names[b] for b in targets]
        table["measured_flag"] = [b in set(layout["measured_buses"]) for b in targets]
        table["zero_injection_flag"] = [b in set(zi) for b in targets]
        table["w_physical_pu2"] = res["predictions"]["test"]["w"]
        noise_rows.append(table)
    pd.concat(hyper_rows, ignore_index=True).to_csv(out / "models" / "hyperparameters.csv", index=False)
    pd.concat(noise_rows, ignore_index=True).to_csv(out / "models" / "per_output_noise.csv", index=False)

    reproduction = _reproduce_pilot(gps["original_inputs"]["predictions"]["test"], season)
    if reproduction is not None:
        write_json(out / "models" / "pilot_reproduction.json", reproduction)
        log(f"[{season}] original-input GP vs pilot: max |d mean| {reproduction['max_abs_mean_difference_pu']:.2e}")

    # ------------------------------------------------------------------ features (inference-time)
    roles = ctx["input_roles"]
    features = {ds: vm.operating_features(ctx["data"][ds]["X_zi"], roles) for ds in gp_stage.DATASETS}
    for ds, frame in features.items():
        meta = ctx["data"][ds]["meta"]
        frame.assign(day_of_year=meta["day"].astype(int).to_numpy(),
                     simbench_step=meta["simbench_step"].astype(int).to_numpy()).to_parquet(
            out / "features" / f"{ds}_features.parquet", index=False)

    zi_pred = gps["zi_inputs"]["predictions"]
    cal, test = zi_pred["calibration"], zi_pred["test"]
    w0 = cal["w"]
    days_cal = ctx["data"]["calibration"]["meta"]["day"].astype(int).to_numpy()
    days_test = ctx["data"]["test"]["meta"]["day"].astype(int).to_numpy()
    step_test = ctx["data"]["test"]["meta"]["step_in_day"].astype(int).to_numpy()
    e_cal = cal["y"] - cal["mean"]

    # ------------------------------------------------------------------ selection (variance-model days only)
    log(f"[{season}] variance-model selection on days {sorted(set(days_cal.tolist()))}")
    protocol = sel.run_protocol(e_cal, cal["v_lat"], w0, features["calibration"], days_cal, log)
    protocol["stage_a_table"].to_csv(out / "selection" / "stage_a_cv.csv", index=False)
    protocol["stage_b_table"].to_csv(out / "selection" / "stage_b_cv.csv", index=False)
    sel.per_day_long(protocol["per_day"]).to_csv(out / "selection" / "cv_per_day.csv", index=False)
    protocol["reference"].to_csv(out / "selection" / "cv_per_day_original_gp.csv", index=False)
    cv_best = sel.spec_from_row(protocol["stage_b_table"].set_index("label").loc[
        protocol["summary"]["stage_b"]["best_label"]].to_dict())
    frozen = {
        "B": protocol["selected"].as_dict(),
        "C": protocol["control_direct"].as_dict(),
        "C_matched_intercept": protocol["control"].as_dict(),
        "S1_direct": vm.VarianceSpec(protocol["selected"].features, protocol["selected"].structure, 0.0,
                                     protocol["selected"].lam_shared, protocol["selected"].lam_dev).as_dict(),
        "S2_cv_best": cv_best.as_dict(),
        "variance_model_days": sorted(int(d) for d in set(days_cal.tolist())),
        "frozen_before_test_evaluation": True,
        "frozen_at_runtime_seconds": time.perf_counter() - t0,
    }
    frozen["sha256_16"] = _spec_hash({k: v for k, v in frozen.items() if k != "frozen_at_runtime_seconds"})
    write_json(out / "selection" / "frozen_specification.json", frozen)
    summary = dict(protocol["summary"])
    summary["note_on_C"] = ("The matched constant control (same intercept treatment as B) is "
                            f"{protocol['control'].label()}; with an infinite intercept penalty it is identical to A. "
                            "The re-estimation control C is therefore the direct constant ML fit on the 5 days.")
    write_json(out / "selection" / "selection_summary.json", summary)

    # read the frozen specification back: the test stage depends only on this file
    with open(out / "selection" / "frozen_specification.json", encoding="utf-8") as file:
        frozen_read = json.load(file)
    spec_b = _spec_from_dict(frozen_read["B"])
    spec_c = _spec_from_dict(frozen_read["C"])
    spec_s1 = _spec_from_dict(frozen_read["S1_direct"])
    spec_s2 = _spec_from_dict(frozen_read["S2_cv_best"])
    log(f"[{season}] frozen B = {spec_b.label()}  (sha {frozen_read['sha256_16']})")

    # ------------------------------------------------------------------ refit on all 5 days
    fitted = {}
    for name, spec in ((B, spec_b), (C, spec_c), (S_DIRECT, spec_s1), (S_CVBEST, spec_s2)):
        Z = vm.feature_tensor(spec.features, features["calibration"], cal["v_lat"])
        fitted[name] = vm.ResidualVarianceModel(spec).fit(e_cal, cal["v_lat"], w0, Z)
    coef_frames = []
    for name, model in fitted.items():
        table, _ = model.coefficients(targets)
        table.insert(0, "configuration", name)
        table.insert(1, "specification", model.spec.label())
        table["simbench_name"] = [names[b] for b in targets]
        coef_frames.append(table)
    pd.concat(coef_frames, ignore_index=True).to_csv(out / "variance_model" / "coefficients.csv", index=False)
    write_json(out / "variance_model" / "fit_results.json",
               {name: {"spec": m.spec.as_dict(), **m.result,
                       "feature_center": None if m.transform is None else m.transform.center[0].tolist(),
                       "feature_scale": None if m.transform is None else m.transform.scale.tolist(),
                       "feature_low": None if m.transform is None else m.transform.low[0].tolist(),
                       "feature_high": None if m.transform is None else m.transform.high[0].tolist()}
                for name, m in fitted.items()})
    sel.fold_coefficients(spec_b, e_cal, cal["v_lat"], w0, features["calibration"], days_cal, targets).to_csv(
        out / "variance_model" / "fold_coefficients_B.csv", index=False)
    sel.learning_curve({"B": spec_b, "C_direct": spec_c, "A_original": vm.VarianceSpec((), "constant", math.inf)},
                       e_cal, cal["v_lat"], w0, features["calibration"], days_cal).to_csv(
        out / "variance_model" / "learning_curve.csv", index=False)
    sel.conditional_bias(e_cal, features["calibration"], days_cal).to_csv(
        out / "variance_model" / "conditional_bias_variance_model_days.csv", index=False)

    # ------------------------------------------------------------------ residual variances
    w = {"calibration": {}, "test": {}}
    for ds, pred in (("calibration", cal), ("test", test)):
        w[ds][A] = np.broadcast_to(w0[None, :], pred["v_lat"].shape).copy()
        for name, model in fitted.items():
            Z = vm.feature_tensor(model.spec.features, features[ds], pred["v_lat"])
            w[ds][name] = model.residual_variance(w0, Z)
        Zb = vm.feature_tensor(spec_b.features, features[ds], pred["v_lat"])
        w[ds][S_UNCLIPPED] = fitted[B].residual_variance(w0, Zb, clip=False)
    for ds in w:
        for name, arr in w[ds].items():
            if not (np.isfinite(arr).all() and (arr > 0).all()):
                raise RuntimeError(f"Invalid residual variance for {name} on {ds}.")

    # ------------------------------------------------------------------ evaluation (test days)
    log(f"[{season}] evaluating {len(np.unique(days_test))} test days")
    scopes = ev.bus_scopes(layout, zi)
    pred0 = gps["original_inputs"]["predictions"]
    configs = {
        "test": {A0: (pred0["test"]["mean"], pred0["test"]["v_lat"], pred0["test"]["w"]),
                 **{n: (test["mean"], test["v_lat"], w["test"][n]) for n in (A, B, C)}},
        "calibration": {A0: (pred0["calibration"]["mean"], pred0["calibration"]["v_lat"], pred0["calibration"]["w"]),
                        **{n: (cal["mean"], cal["v_lat"], w["calibration"][n]) for n in (A, B, C)}},
    }
    sensitivity = {n: (test["mean"], test["v_lat"], w["test"][n]) for n in (A, B, S_DIRECT, S_CVBEST, S_UNCLIPPED)}
    # identical mean and latent variance across A, B, C (same arrays by construction; checked anyway)
    for n in (B, C):
        assert configs["test"][n][0] is configs["test"][A][0] and configs["test"][n][1] is configs["test"][A][1]

    pooled_all, daily_all = [], []
    for ds, days in (("test", days_test), ("calibration", days_cal)):
        pooled, daily = ev.pooled_tables((test if ds == "test" else cal)["y"], configs[ds], days, scopes)
        pooled.insert(0, "dataset", ds)
        daily.insert(0, "dataset", ds)
        pooled_all.append(pooled)
        daily_all.append(daily)
    pooled = pd.concat(pooled_all, ignore_index=True)
    pooled["note"] = np.where(pooled["dataset"] == "calibration",
                              "in-sample for B and C (fitted on these days); see selection/ for LODO CV", "")
    pooled.to_csv(out / "metrics" / "pooled_metrics.csv", index=False)
    daily = pd.concat(daily_all, ignore_index=True)
    daily.to_csv(out / "metrics" / "daily_metrics.csv", index=False)
    daily_test = daily[daily["dataset"] == "test"]
    ev.paired_day_tests(daily_test, PAIRS).to_csv(out / "metrics" / "paired_day_tests.csv", index=False)
    ev.bus_table(test["y"], configs["test"], layout, zi).to_csv(out / "metrics" / "bus_metrics.csv", index=False)

    sens_pooled, _ = ev.pooled_tables(test["y"], sensitivity, days_test, scopes)
    sens_pooled.to_csv(out / "metrics" / "sensitivity_pooled_metrics.csv", index=False)

    payload = ctx["payload"]
    conditions = {ds: ev.ground_truth_conditions(ctx["net"], payload,
                                                 ctx["data"][ds]["meta"]["simbench_step"].astype(int).to_numpy(), targets)
                  for ds in gp_stage.DATASETS}
    for ds, frame in conditions.items():
        frame.assign(day_of_year=ctx["data"][ds]["meta"]["day"].astype(int).to_numpy()).to_parquet(
            out / "features" / f"{ds}_ground_truth_conditions.parquet", index=False)
    bins = ev.condition_bins(conditions["test"], features["test"], step_test)
    ev.conditional_table(test["y"], configs["test"], bins, scopes, days_test).to_csv(
        out / "metrics" / "conditional_metrics.csv", index=False)
    ev.reliability_table(test["y"], configs["test"], scopes).to_csv(out / "metrics" / "reliability.csv", index=False)
    ev.pit_histogram(test["y"], configs["test"], scopes).to_csv(out / "metrics" / "pit_histogram.csv", index=False)
    binned, corr = ev.error_vs_uncertainty(test["y"], configs["test"], days_test,
                                           {k: scopes[k] for k in ("all_predicted_buses", "measured", "unmeasured")})
    binned.to_csv(out / "metrics" / "error_vs_uncertainty_binned.csv", index=False)
    corr.to_csv(out / "metrics" / "error_vs_uncertainty_summary.csv", index=False)

    # ------------------------------------------------------------------ residual-variance magnitudes
    rv = []
    for name in (B, C, S_DIRECT, S_CVBEST):
        rv.append(ev.residual_variance_table(w0, {ds: w[ds][name] for ds in w},
                                             {"calibration": cal["v_lat"], "test": test["v_lat"]}, layout, zi, name))
    pd.concat(rv, ignore_index=True).to_csv(out / "residual_variance" / "residual_variance_by_bus.csv", index=False)
    multiplier_rows = []
    for ds in w:
        for name in (B, C, S_DIRECT, S_CVBEST, S_UNCLIPPED):
            ratio = (w[ds][name] / w0[None, :]).ravel()
            q = np.quantile(ratio, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
            multiplier_rows.append({"dataset": ds, "configuration": name, "mean": float(ratio.mean()),
                                    "geometric_mean": float(np.exp(np.mean(np.log(ratio)))),
                                    **{f"q{int(p * 100):02d}": float(v) for p, v in
                                       zip([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0], q)}})
    pd.DataFrame(multiplier_rows).to_csv(out / "residual_variance" / "multiplier_distribution.csv", index=False)

    # ------------------------------------------------------------------ representativeness and error structure
    ev.representativeness(features["calibration"], features["test"], days_cal, days_test).to_csv(
        out / "representativeness" / "feature_ranges.csv", index=False)
    daily_features = []
    for ds, frame in features.items():
        meta_days = ctx["data"][ds]["meta"]["day"].astype(int).to_numpy()
        g = frame.assign(day_of_year=meta_days).groupby("day_of_year").agg(["mean", "min", "max"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        daily_features.append(g.reset_index().assign(dataset=ds))
    pd.concat(daily_features, ignore_index=True).to_csv(out / "representativeness" / "daily_features.csv", index=False)
    clipping = {ds: (fitted[B].transform.clipped_fraction(
        vm.feature_tensor(spec_b.features, features[ds], (cal if ds == "calibration" else test)["v_lat"])).tolist()
        if fitted[B].transform is not None else []) for ds in features}
    write_json(out / "representativeness" / "error_structure.json", {
        "variance_model_days": ev.error_structure(e_cal, days_cal),
        "test_days": ev.error_structure(test["y"] - test["mean"], days_test),
        "B_feature_clipped_fraction": {"features": list(spec_b.features), **clipping},
        "test_post_hoc_in_sample_share_explained_by_linear_conditional_mean":
            ev.conditional_bias_test(test["y"] - test["mean"], features["test"], days_test,
                                     ("p_sum", "q_sum", "v_mean", "v_spread", "p_min")),
    })

    # ------------------------------------------------------------------ post-hoc data-sufficiency diagnostic
    post_hoc_cross_fit(out, test, w0, features["test"], days_test, {B: spec_b, C: spec_c, S_DIRECT: spec_s1}, scopes)

    # ------------------------------------------------------------------ predictions
    export_predictions(out, ctx, layout, zi, cal, test, pred0, w)

    # ------------------------------------------------------------------ figures, dashboard, report, manifest
    if not presentation:
        write_json(out / "manifest.json", build_manifest(season, out, ctx, gps, frozen_read, reproduction,
                                                         time.perf_counter() - t0))
        return out
    from .dashboard import build_dashboard
    from .figures import make_figures
    from .report import write_report

    # the presentation layer reads the manifest (bus order, provenance): write it first, refresh it at the end
    write_json(out / "manifest.json", build_manifest(season, out, ctx, gps, frozen_read, reproduction,
                                                     time.perf_counter() - t0))
    make_figures(out)
    build_dashboard(out)
    write_report(out)
    write_json(out / "manifest.json", build_manifest(season, out, ctx, gps, frozen_read, reproduction,
                                                     time.perf_counter() - t0))
    log(f"[{season}] heteroscedastic experiment finished in {time.perf_counter() - t0:.0f} s -> {out}")
    return out


def _reproduce_pilot(pred, season):
    path = RESULTS_ROOT / season / "predictions" / "test_predictions.parquet"
    if not path.exists():
        return None
    pilot = pd.read_parquet(path, columns=["quantity", "simbench_step", "bus", "mean", "std_raw"])
    pilot = pilot[pilot["quantity"] == "vm_pu"]
    n_bus = pred["mean"].shape[1]
    mean = pilot["mean"].to_numpy().reshape(-1, n_bus)
    std = pilot["std_raw"].to_numpy().reshape(-1, n_bus)
    own_std = np.sqrt(pred["v_lat"] + pred["w"][None, :])
    return {"reference": str(path.relative_to(RESULTS_ROOT.parent)),
            "max_abs_mean_difference_pu": float(np.max(np.abs(mean - pred["mean"]))),
            "max_relative_std_difference": float(np.max(np.abs(std - own_std) / std)),
            "note": "read only, for the retraining check; nothing of the pilot is used for modelling"}


def post_hoc_cross_fit(out, test, w0, features_test, days_test, specs, scopes):
    """POST-HOC, NOT USED FOR ANY CHOICE: leave-one-test-day-out refits on the test days.

    Estimates how much the *same model classes* could gain with 60 days of
    variance-model data instead of 5 (data-sufficiency question). Not an
    evaluated configuration.
    """
    e = test["y"] - test["mean"]
    rows = []
    for name, spec in specs.items():
        Z = vm.feature_tensor(spec.features, features_test, test["v_lat"])
        for day in np.unique(days_test):
            tr, te = days_test != day, days_test == day
            model = vm.ResidualVarianceModel(spec).fit(e[tr], test["v_lat"][tr], w0, Z[tr])
            wd = model.residual_variance(w0, Z[te])
            for scope in ("all_predicted_buses", "unmeasured"):
                cols = scopes[scope]
                m = ev.marginal_metrics(test["y"][te][:, cols], test["mean"][te][:, cols],
                                        np.sqrt(test["v_lat"][te][:, cols] + wd[:, cols]))
                rows.append({"post_hoc": True, "model_class": name, "specification": spec.label(),
                             "scope": scope, "held_out_test_day": int(day), **m})
        full = vm.ResidualVarianceModel(spec).fit(e, test["v_lat"], w0, Z)
        table, _ = full.coefficients([0] * len(w0))
        table.assign(model_class=name).to_csv(out / "post_hoc" / f"coefficients_fitted_on_all_test_days_{name}.csv",
                                              index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "post_hoc" / "test_day_cross_fitted_daily.csv", index=False)
    pooled = frame.groupby(["model_class", "specification", "scope"])[
        ["nlpd", "crps", "coverage_95", "mean_interval_width_95", "z_rms"]].mean().reset_index()
    pooled.to_csv(out / "post_hoc" / "test_day_cross_fitted_summary.csv", index=False)
    with open(out / "post_hoc" / "README.md", "w", encoding="utf-8") as file:
        file.write("# Post-hoc data-sufficiency diagnostic (not an evaluated configuration)\n\n"
                   "Leave-one-test-day-out refits of the frozen B, C and S1 (B with a direct intercept) model classes on "
                   "the 61 test days: each test "
                   "day is scored by a variance model fitted on the other 60 test days. This estimates what the same "
                   "model classes could achieve with ~60 days of variance-model data. It was run after the primary "
                   "evaluation, never influenced the specification (frozen in `selection/frozen_specification.json`), "
                   "and must not be read as a result of configuration B.\n")


def export_predictions(out, ctx, layout, zi, cal, test, pred0, w):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    for ds, pred in (("calibration", cal), ("test", test)):
        meta = ctx["data"][ds]["meta"]
        n_rows, n_bus = pred["mean"].shape

        def tile(values):
            return np.repeat(np.asarray(values), n_bus)

        frame = pd.DataFrame({
            "dataset": "variance_model" if ds == "calibration" else "test",
            "timestamp": tile(meta["timestamp"].astype(str).to_numpy()),
            "simbench_step": tile(meta["simbench_step"].astype(np.int32).to_numpy()),
            "day_of_year": tile(meta["day_of_year"].astype(np.int16).to_numpy()),
            "step_in_day": tile(meta["step_in_day"].astype(np.int16).to_numpy()),
            "bus": np.tile(np.asarray(targets, dtype=np.int16), n_rows),
            "simbench_name": np.tile(np.asarray([layout["bus_names"][b] for b in targets], dtype=object), n_rows),
            "measured_flag": np.tile(np.asarray([b in measured for b in targets]), n_rows),
            "zero_injection_flag": np.tile(np.asarray([b in set(zi) for b in targets]), n_rows),
            "y_true": pred["y"].ravel(),
            "mean": pred["mean"].ravel(),
            "v_latent": pred["v_lat"].ravel(),
            "w_A": w[ds][A].ravel(),
            "w_B": w[ds][B].ravel(),
            "w_C": w[ds][C].ravel(),
            "mean_A0": pred0[ds]["mean"].ravel(),
            "v_latent_A0": pred0[ds]["v_lat"].ravel(),
            "w_A0": np.broadcast_to(pred0[ds]["w"][None, :], pred0[ds]["v_lat"].shape).ravel(),
        })
        name = "variance_model_predictions" if ds == "calibration" else "test_predictions"
        frame.to_parquet(out / "predictions" / f"{name}.parquet", index=False, compression="zstd")


def build_manifest(season, out, ctx, gps, frozen, reproduction, seconds):
    layout, split = ctx["layout"], ctx["split"]
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    return {
        "result_format_version": RESULT_FORMAT_VERSION,
        "package_version": __version__,
        "season": season,
        "quantity": "vm_pu",
        "unit": UNITS["vm_pu"],
        "network": NETWORK,
        "split": {"training_days": split["training_days"], "variance_model_days": split["calibration_days"],
                  "test_days": split["test_days"],
                  "note": "identical to the calibration pilot; the 5 'calibration' days are used only for the variance model"},
        "zero_injection_buses": [{"bus": b, "simbench_name": layout["bus_names"][b],
                                  "measured": b in set(layout["measured_buses"])} for b in ctx["zi_buses"]],
        "measured_buses": layout["measured_buses"],
        "bus_order": [{"position": i, "bus": b, "simbench_name": layout["bus_names"][b],
                       "measured": b in set(layout["measured_buses"]), "zero_injection": b in set(ctx["zi_buses"])}
                      for i, b in enumerate(layout["target_buses"])],
        "configurations": CONFIG_DESCRIPTIONS,
        "primary_configurations": list(PRIMARY),
        "frozen_specification": frozen,
        "gp": {variant: {"hyperparameters": res["hyperparameters"], "log_marginal_likelihood": res["log_marginal_likelihood"],
                         "n_inputs": len(res["input_columns"]), "optimizer_result": res["optimizer_result"]}
               for variant, res in gps.items()},
        "pilot_reproduction": reproduction,
        "not_applied": ["global/per-bus uncertainty calibration of the pilot", "constant variance scaling factors",
                        "cross-bus residual correlation", "joint predictive covariance", "Monte Carlo propagation"],
        "runtime_seconds": seconds,
        "package_versions": package_versions(),
        **git_state(),
        "files": files,
    }
