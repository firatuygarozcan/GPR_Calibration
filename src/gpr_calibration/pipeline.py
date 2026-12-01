"""One season of the calibration experiment, end to end.

1. clean AC power flow for the season's timesteps only (cached per season);
2. original PhI-GPR split; 5 of the 30 training days held out for calibration;
3. per target (|V|, theta_rel): shared-kernel GP fitted on the 25 training days,
   then the per-output-noise GP warm-started from it (PhI-GPR variant, unchanged);
   reference predictors (bus mean, ridge) on the same rows;
4. predictions for calibration and test days (means are never modified);
5. variance scaling (global vs regularized per-bus) and residual correlation,
   learned on the calibration days only;
6. marginal, joint and line-difference evaluation; physical consistency of the
   mean state and Monte Carlo propagation of the predictive uncertainty;
7. exports below ``results/<season>/``.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .baselines import make_baseline
from .calibration import fit_calibration, standardized_residuals
from .config import (
    CALIBRATION_NOISE_SEED,
    CORRELATION_CV_GRID,
    COVERAGE_LEVELS,
    ENERGY_SCORE_SAMPLES,
    GAUSSIAN_95_MULTIPLIER,
    GPR_ALPHA,
    MEASUREMENTS,
    N_CALIBRATION_DAYS,
    NETWORK,
    NOISE_MODEL,
    OUTPUT_ROOT,
    PER_BUS_SELECTION_SE,
    PROPAGATION_SAMPLES,
    RANDOM_SEED,
    REFERENCE_MODELS,
    RESULTS_ROOT,
    SENSOR_RATIO,
    SENSOR_SEED,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    TARGETS,
    TEST_BATCH_DAYS,
    TEST_NOISE_SEED,
    TRAIN_NOISE_SEED,
    USE_MEASUREMENT_NOISE,
    VARIOGRAM_ORDER,
)
from .covariance import correlation_frame, estimate_correlation
from .dataset import ANGLE, UNITS, VOLTAGE, state_matrices, target_column
from .evaluation import (
    joint_tables,
    line_difference_tables,
    long_metrics,
    marginal_tables,
    shrinkage_sensitivity,
)
from .ground_truth import build_season_ground_truth, load_season_payload, safe_name
from .models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from .models.shared_kernel import KERNEL_SPECS, GPyTorchDSSEGaussianProcess
from .network import experiment_layout, load_network, network_lines
from .physics import LineLoadingModel, YbusModel, mean_state_consistency, propagate_uncertainty, reference_set_point
from .provenance import git_state, package_versions, write_json
from .timeline import build_simbench_timeline, calibration_split, day_table

TARGET_LABELS = {VOLTAGE: "voltage magnitude", ANGLE: "voltage angle (relative to the transformer offset)"}
UNCERTAINTY_RAW = "raw"
UNCERTAINTY_GLOBAL = "calibrated_global"
UNCERTAINTY_BUS = "calibrated_per_bus"
JOINT_MODELS = ("raw_independent", "calibrated_independent", "calibrated_joint")
RESULT_FORMAT_VERSION = "gpr_calibration_results_v1"


def quiet_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")


def model_directory(season):
    return OUTPUT_ROOT / safe_name(NETWORK) / "models" / season


REUSE_CHECKPOINTS = False


def _load_matching_checkpoints(X, Y, quantity, checkpoint_dir, tag):
    """Saved (shared, per-output) models, only if trained on exactly these rows with the same spec."""
    prefix = "voltage" if quantity == VOLTAGE else "angle"
    paths = [checkpoint_dir / f"{prefix}_{tag}_shared.pth", checkpoint_dir / f"{prefix}_{tag}_per_output.pth"]
    if not all(p.exists() for p in paths):
        return None
    shared = GPyTorchDSSEGaussianProcess.load(paths[0])
    model = PerOutputNoiseDSSEGaussianProcess.load(paths[1])
    probe = PerOutputNoiseDSSEGaussianProcess(kernel_spec=KERNEL_SPECS[quantity], verbose=False)
    x_scaled, y_normalized = probe._prepare(X, Y)
    same = (
        model.kernel_spec == KERNEL_SPECS[quantity]
        and list(model.target_columns) == list(Y.columns)
        and list(model.input_columns) == list(X.columns)
        and np.array_equal(model.model.train_x.numpy(), x_scaled)
        and np.array_equal(model.model.train_y.numpy(), y_normalized)
    )
    return (model, shared) if same else None


def fit_gp(X, Y, quantity, checkpoint_dir, tag):
    """Shared-kernel fit, then the per-output-noise fit warm-started from it (PhI-GPR procedure)."""
    spec = KERNEL_SPECS[quantity]
    label = TARGET_LABELS[quantity]
    if REUSE_CHECKPOINTS:
        loaded = _load_matching_checkpoints(X, Y, quantity, checkpoint_dir, tag)
        if loaded is not None:
            return loaded[0], loaded[1], {"shared_fit_seconds": None, "per_output_fit_seconds": None,
                                          "loaded_from_checkpoint": True}
    start = time.perf_counter()
    shared = GPyTorchDSSEGaussianProcess(kernel_spec=spec, target_label=label, verbose=False).fit(X, Y)
    shared_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model = PerOutputNoiseDSSEGaussianProcess(kernel_spec=spec, target_label=label, verbose=False).fit(
        X, Y, shared_model=shared, warm_start_source=f"shared_model_fitted_in_pipeline:{tag}"
    )
    per_output_seconds = time.perf_counter() - start
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prefix = "voltage" if quantity == VOLTAGE else "angle"
    shared.save(checkpoint_dir / f"{prefix}_{tag}_shared.pth")
    model.save(checkpoint_dir / f"{prefix}_{tag}_per_output.pth")
    return model, shared, {"shared_fit_seconds": shared_seconds, "per_output_fit_seconds": per_output_seconds}


def predict_batched(model, X, meta, batch_days=TEST_BATCH_DAYS):
    """Predict whole days in batches of ``TEST_BATCH_DAYS`` (as PhI-GPR); returns arrays in row order."""
    days = meta["day"].astype(int).to_numpy()
    unique = list(dict.fromkeys(days.tolist()))
    means, stds = [], []
    for start in range(0, len(unique), batch_days):
        rows = np.isin(days, unique[start:start + batch_days])
        mean, std = model.predict(X.loc[rows])
        means.append(mean.to_numpy(float))
        stds.append(std.to_numpy(float))
    mean, std = np.vstack(means), np.vstack(stds)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise RuntimeError("Non-finite or non-positive predictions.")
    return mean, std


def representativeness(day_frame, data, layout):
    """Per-day load and voltage statistics; calibration days ranked within the 30 original training days."""
    rows = []
    for split_name in ("train", "calibration", "test"):
        X_clean = data[split_name]["X_clean"]
        meta = data[split_name]["meta"]
        y_v = data[split_name]["Y"][VOLTAGE]
        p_cols = [c for c in X_clean.columns if c.endswith("_p_mw")]
        unmeasured_cols = [target_column(VOLTAGE, b) for b in layout["unmeasured_buses"]]
        for day, idx in meta.groupby(meta["day"].astype(int)).groups.items():
            rows.append({
                "day_of_year": int(day),
                "measured_p_sum_mean_mw": float(X_clean.loc[idx, p_cols].sum(axis=1).mean()),
                "measured_p_sum_max_mw": float(X_clean.loc[idx, p_cols].sum(axis=1).max()),
                "unmeasured_vm_mean_pu": float(y_v.loc[idx, unmeasured_cols].to_numpy().mean()),
                "unmeasured_vm_min_pu": float(y_v.loc[idx, unmeasured_cols].to_numpy().min()),
            })
    stats = pd.DataFrame(rows)
    frame = day_frame.merge(stats, on="day_of_year", how="left")
    original = frame[frame["original_role"] == "train"]
    for column in ("measured_p_sum_mean_mw", "unmeasured_vm_mean_pu"):
        ranks = original[column].rank(pct=True)
        frame.loc[original.index, f"{column}_percentile_in_original_training"] = ranks
    return frame


def run_season(season, results_root=RESULTS_ROOT, reference_results=None, verbose=True):
    quiet_warnings()
    t0 = time.perf_counter()
    log = print if verbose else (lambda *a, **k: None)
    out = Path(results_root) / season
    for sub in ("split", "models", "predictions", "calibration", "covariance", "metrics", "physical_consistency"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    net = load_network(NETWORK)
    layout = experiment_layout(net)
    gt_report = build_season_ground_truth(net, NETWORK, season)
    payload = load_season_payload(net, NETWORK, season)
    angle_reference = gt_report["angle_reference"]
    theta_offset = float(angle_reference["theta_offset_degree"])
    timeline = build_simbench_timeline(net)
    split = calibration_split(season)
    log(f"[{season}] train {len(split['training_days'])} days, calibration {split['calibration_days']}, "
        f"test {len(split['test_days'])} days")

    seeds = {"train": TRAIN_NOISE_SEED, "calibration": CALIBRATION_NOISE_SEED, "test": TEST_NOISE_SEED}
    day_lists = {"train": split["training_days"], "calibration": split["calibration_days"], "test": split["test_days"]}
    data = {name: state_matrices(net, NETWORK, layout, day_lists[name], seeds[name], theta_offset) for name in seeds}
    input_columns = list(data["train"]["X"].columns)
    days_frame = representativeness(day_table(split, timeline), data, layout)
    days_frame.to_csv(out / "split" / "days.csv", index=False)

    targets = layout["target_buses"]
    columns = {q: [target_column(q, b) for b in targets] for q in TARGETS}
    arrays = {}  # (dataset, quantity) -> dict(y, mean, std_raw)
    kernel_rows, noise_rows, opt_frames, fit_records, baseline_rows = [], [], [], [], []
    baseline_predictions = {}
    groups = data["train"]["meta"]["day"].astype(int).to_numpy()
    for quantity in TARGETS:
        X_train, Y_train = data["train"]["X"], data["train"]["Y"][quantity][columns[quantity]]
        model, shared, seconds = fit_gp(X_train, Y_train, quantity, model_directory(season), "train25")
        fit_note = "loaded checkpoint" if seconds.get("loaded_from_checkpoint") else f"{seconds['per_output_fit_seconds']:.0f} s"
        log(f"[{season}/{quantity}] {model.kernel_string()} ({fit_note})")
        summary = model.kernel_summary()
        summary.insert(0, "quantity", quantity)
        summary.insert(0, "season", season)
        summary["shared_fit_seconds"] = seconds["shared_fit_seconds"]
        summary["n_training_rows"] = len(X_train)
        kernel_rows.append(summary)
        table = model.noise_table()
        table.insert(0, "bus", targets)
        table.insert(0, "quantity", quantity)
        table.insert(0, "season", season)
        table["simbench_name"] = [layout["bus_names"][b] for b in targets]
        table["measured_flag"] = [b in set(layout["measured_buses"]) for b in targets]
        table["unit"] = UNITS[quantity]
        noise_rows.append(table)
        trace = model.optimization_frame()
        trace.insert(0, "quantity", quantity)
        trace.insert(0, "season", season)
        opt_frames.append(trace)
        fit_records.append({"quantity": quantity, **seconds, "warm_start": model.warm_start,
                            "optimizer_result": model.optimizer_result,
                            "shared_optimizer_result": shared.optimizer_result,
                            "log_marginal_likelihood": float(model.log_marginal_likelihood_value_)})
        for dataset in ("calibration", "test"):
            mean, std = predict_batched(model, data[dataset]["X"], data[dataset]["meta"])
            y = data[dataset]["Y"][quantity][columns[quantity]].to_numpy(float)
            arrays[(dataset, quantity)] = {"y": y, "mean": mean, "std_raw": std}
        for name in REFERENCE_MODELS:
            baseline = make_baseline(name).fit(X_train, Y_train, groups=groups)
            baseline_rows.append({"season": season, "quantity": quantity, **baseline.summary()})
            mean, std = baseline.predict(data["test"]["X"])
            baseline_predictions[(name, quantity)] = (mean.to_numpy(float), std.to_numpy(float))

    pd.concat(kernel_rows, ignore_index=True).to_csv(out / "models" / "hyperparameters.csv", index=False)
    pd.concat(noise_rows, ignore_index=True).to_csv(out / "models" / "per_output_noise.csv", index=False)
    pd.concat(opt_frames, ignore_index=True).to_csv(out / "models" / "optimization_log.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(out / "models" / "baseline_parameters.csv", index=False)

    # ------------------------------------------------------------- calibration
    cal_days = data["calibration"]["meta"]["day"].astype(int).to_numpy()
    calibration = {}
    scaling_tables, cv_tables, correlation_summaries, corr_cv_tables = [], [], {}, []
    for quantity in TARGETS:
        cal = arrays[("calibration", quantity)]
        table, summary, cv = fit_calibration(cal["y"], cal["mean"], cal["std_raw"], cal_days, targets)
        table.insert(0, "quantity", quantity)
        table.insert(0, "season", season)
        table.insert(3, "bus_name", [layout["bus_names"][b] for b in targets])
        table.insert(4, "measured_flag", [b in set(layout["measured_buses"]) for b in targets])
        cv.insert(0, "quantity", quantity)
        cv.insert(0, "season", season)
        scaling_tables.append(table)
        cv_tables.append(cv)
        a_global = np.full(len(targets), summary["a_global"])
        a_bus = table["a_per_bus"].to_numpy(float)
        a_selected = table["a_selected"].to_numpy(float)
        # Correlation from the calibrated standardized residuals of the calibration days.
        u = standardized_residuals(cal["y"], cal["mean"], cal["std_raw"]) / a_selected[None, :]
        C, R, corr_summary, corr_cv = estimate_correlation(u, cal_days)
        corr_cv.insert(0, "quantity", quantity)
        corr_cv.insert(0, "season", season)
        corr_cv_tables.append(corr_cv)
        correlation_summaries[quantity] = corr_summary
        correlation_frame(C, targets, layout["bus_names"]).to_csv(out / "covariance" / f"correlation_{quantity}.csv")
        correlation_frame(R, targets, layout["bus_names"]).to_csv(
            out / "covariance" / f"sample_correlation_{quantity}.csv")
        calibration[quantity] = {"summary": summary, "a_global": a_global, "a_per_bus": a_bus,
                                 "a_selected": a_selected, "selected": summary["selection"]["selected"], "C": C,
                                 "R": R, "delta_used": corr_summary["delta_used"]}
        for dataset in ("calibration", "test"):
            arr = arrays[(dataset, quantity)]
            arr[UNCERTAINTY_GLOBAL] = arr["std_raw"] * a_global[None, :]
            arr[UNCERTAINTY_BUS] = arr["std_raw"] * a_bus[None, :]
            arr["std_cal"] = arr["std_raw"] * a_selected[None, :]
        log(f"[{season}/{quantity}] a_global={summary['a_global']:.4f}, per-bus weight "
            f"{summary['per_bus']['shrinkage_weight']:.3f}, selected {summary['selection']['selected']}; "
            f"correlation delta={corr_summary['delta_used']:.3f} (LW {corr_summary['delta_ledoit_wolf']:.3f}, "
            f"CV {corr_summary['delta_cv_optimum']:.2f})")

    pd.concat(scaling_tables, ignore_index=True).to_csv(out / "calibration" / "scaling_factors.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "calibration" / "scaling_cross_validation.csv", index=False)
    pd.concat(corr_cv_tables, ignore_index=True).to_csv(out / "covariance" / "shrinkage_cross_validation.csv", index=False)
    write_json(out / "calibration" / "calibration_summary.json",
               {q: calibration[q]["summary"] for q in TARGETS})
    write_json(out / "covariance" / "covariance_summary.json", correlation_summaries)

    # ------------------------------------------------------------- predictions export
    prediction_frames = []
    for dataset in ("calibration", "test"):
        meta = data[dataset]["meta"]
        for quantity in TARGETS:
            arr = arrays[(dataset, quantity)]
            prediction_frames.append(long_prediction_frame(season, dataset, quantity, meta, arr, layout,
                                                           calibration[quantity]))
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions[predictions["dataset"] == "test"].to_parquet(
        out / "predictions" / "test_predictions.parquet", index=False, compression="zstd")
    predictions[predictions["dataset"] == "calibration"].to_parquet(
        out / "predictions" / "calibration_predictions.parquet", index=False, compression="zstd")
    baseline_frames = []
    for (name, quantity), (mean, std) in baseline_predictions.items():
        arr = {"y": arrays[("test", quantity)]["y"], "mean": mean, "std_raw": std}
        frame = long_prediction_frame(season, "test", quantity, data["test"]["meta"], arr, layout, None)
        baseline_frames.append(frame.assign(model=name))
    pd.concat(baseline_frames, ignore_index=True).to_parquet(
        out / "predictions" / "baseline_test_predictions.parquet", index=False, compression="zstd")

    # ------------------------------------------------------------- marginal metrics
    pooled, bus, daily, daily_bus = [], [], [], []
    for dataset in ("calibration", "test"):
        days = data[dataset]["meta"]["day"].astype(int).to_numpy()
        for quantity in TARGETS:
            arr = arrays[(dataset, quantity)]
            selected = UNCERTAINTY_BUS if calibration[quantity]["selected"] == "per_bus" else UNCERTAINTY_GLOBAL
            stds = {UNCERTAINTY_RAW: arr["std_raw"], UNCERTAINTY_GLOBAL: arr[UNCERTAINTY_GLOBAL],
                    UNCERTAINTY_BUS: arr[UNCERTAINTY_BUS]}
            frames = marginal_tables(season, dataset, "gp", quantity, UNITS[quantity], arr["y"], arr["mean"],
                                     stds, days, layout, selected=selected)
            for target, frame in zip((pooled, bus, daily, daily_bus), frames):
                target.append(frame)
    test_days = data["test"]["meta"]["day"].astype(int).to_numpy()
    for (name, quantity), (mean, std) in baseline_predictions.items():
        frames = marginal_tables(season, "test", name, quantity, UNITS[quantity], arrays[("test", quantity)]["y"],
                                 mean, std if isinstance(std, dict) else {UNCERTAINTY_RAW: std}, test_days, layout)
        pooled.append(frames[0])
        bus.append(frames[1])
    pooled = pd.concat(pooled, ignore_index=True)
    pooled.to_csv(out / "metrics" / "pooled_metrics.csv", index=False)
    long_metrics(pooled).to_csv(out / "metrics" / "metrics.csv", index=False)
    pd.concat(bus, ignore_index=True).to_csv(out / "metrics" / "bus_metrics.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(out / "metrics" / "daily_metrics.csv", index=False)
    pd.concat(daily_bus, ignore_index=True).to_csv(out / "metrics" / "daily_bus_metrics.csv", index=False)

    # ------------------------------------------------------------- joint metrics
    joint_pooled, joint_daily, joint_steps = [], [], []
    for dataset in ("calibration", "test"):
        meta = data[dataset]["meta"]
        for quantity in TARGETS:
            arr = arrays[(dataset, quantity)]
            variants = {"raw_independent": (arr["std_raw"], None),
                        "calibrated_independent": (arr["std_cal"], None),
                        "calibrated_joint": (arr["std_cal"], calibration[quantity]["C"])}
            frames = joint_tables(season, dataset, quantity, UNITS[quantity], arr["y"], arr["mean"], variants,
                                  meta["day"].astype(int).to_numpy(), meta["simbench_step"].astype(int).to_numpy(),
                                  layout, seed=RANDOM_SEED)
            joint_pooled.append(frames[0])
            joint_daily.append(frames[1])
            joint_steps.append(frames[2])
    pd.concat(joint_pooled, ignore_index=True).to_csv(out / "metrics" / "joint_metrics.csv", index=False)
    pd.concat(joint_daily, ignore_index=True).to_csv(out / "metrics" / "joint_daily_metrics.csv", index=False)
    pd.concat(joint_steps, ignore_index=True).to_parquet(out / "metrics" / "joint_timestep_scores.parquet",
                                                         index=False, compression="zstd")
    log(f"[{season}] joint scores done ({time.perf_counter() - t0:.0f} s)")

    # ------------------------------------------------------------- line differences
    lines = network_lines(net, targets)
    line_pooled, line_rows = [], []
    for quantity in TARGETS:
        arr = arrays[("test", quantity)]
        variants = {"raw_independent": (arr["std_raw"], None),
                    "calibrated_independent": (arr["std_cal"], None),
                    "calibrated_joint": (arr["std_cal"], calibration[quantity]["C"])}
        frames = line_difference_tables(season, "test", quantity, arr["y"], arr["mean"], variants, lines, layout)
        line_pooled.append(frames[0])
        line_rows.append(frames[1])
    pd.concat(line_pooled, ignore_index=True).to_csv(out / "metrics" / "line_difference_pooled.csv", index=False)
    pd.concat(line_rows, ignore_index=True).to_csv(out / "metrics" / "line_difference_metrics.csv", index=False)

    # ------------------------------------------------------------- post-hoc shrinkage sensitivity (test)
    sensitivity = []
    for quantity in TARGETS:
        arr = arrays[("test", quantity)]
        used = calibration[quantity]["delta_used"]
        deltas = sorted({0.0, 1e-5, 1e-4, 1e-3, 3e-3, used, 0.01, 0.03, 0.1, 0.3, 1.0})
        sensitivity.append(shrinkage_sensitivity(season, "test", quantity, arr["y"], arr["mean"], arr["std_cal"],
                                                 calibration[quantity]["R"], deltas, used, lines, layout))
    pd.concat(sensitivity, ignore_index=True).to_csv(out / "covariance" / "shrinkage_sensitivity_test_post_hoc.csv",
                                                     index=False)

    # ------------------------------------------------------------- physical consistency (test)
    ybus = YbusModel(net)
    line_model = LineLoadingModel(net, ybus)
    reference = reference_set_point(net)
    steps = data["test"]["meta"]["simbench_step"].astype(int).to_numpy()
    mean_targets = {q: arrays[("test", q)]["mean"] for q in TARGETS}
    nodal, line_frame, physics_summary = mean_state_consistency(
        ybus, line_model, payload, steps, mean_targets, layout, theta_offset, reference)
    nodal.to_parquet(out / "physical_consistency" / "nodal_mismatch.parquet", index=False, compression="zstd")
    line_frame.to_parquet(out / "physical_consistency" / "line_loading.parquet", index=False, compression="zstd")
    line_model.mapping.to_csv(out / "physical_consistency" / "line_mapping.csv", index=False)
    predictions_for_propagation = {
        q: (arrays[("test", q)]["mean"], {"std_raw": arrays[("test", q)]["std_raw"],
                                         "std_cal": arrays[("test", q)]["std_cal"]}) for q in TARGETS
    }
    variants = {
        "raw_independent": ("std_raw", None, None),
        "calibrated_independent": ("std_cal", None, None),
        "calibrated_joint": ("std_cal", calibration[VOLTAGE]["C"], calibration[ANGLE]["C"]),
    }
    propagation = propagate_uncertainty(ybus, line_model, payload, steps, predictions_for_propagation, layout,
                                        theta_offset, reference, variants, PROPAGATION_SAMPLES, RANDOM_SEED)
    propagation.insert(0, "season", season)
    propagation.to_csv(out / "physical_consistency" / "uncertainty_propagation.csv", index=False)
    propagation_summary = (
        propagation.groupby(["uncertainty_model", "quantity", "bus_role"])[
            ["coverage_95", "mean_interval_width_95", "crps"]].mean().reset_index()
    )
    propagation_summary.to_csv(out / "physical_consistency" / "uncertainty_propagation_summary.csv", index=False)
    physics_summary["uncertainty_propagation"] = {
        "n_samples": PROPAGATION_SAMPLES,
        "seed": RANDOM_SEED,
        "interval": "central 95 % sample quantile interval",
        "note": "|V| and theta are sampled independently of each other (two separate 43 x 43 models); "
                "the reference bus is fixed at its set point.",
    }
    write_json(out / "physical_consistency" / "physical_consistency_summary.json", physics_summary)
    log(f"[{season}] physical consistency done ({time.perf_counter() - t0:.0f} s)")

    # ------------------------------------------------------------- reproduction check
    reproduction = None
    if reference_results is not None:
        from .reproduction import reproduce_original

        reproduction = reproduce_original(season, net, layout, theta_offset, data, Path(reference_results),
                                          out / "reproduction", log)

    from .figures import make_figures
    from .report import write_report

    def manifest_now():
        return build_manifest(season, split, layout, gt_report, angle_reference, input_columns, calibration,
                              correlation_summaries, fit_records, out, reproduction, time.perf_counter() - t0)

    # Figures and report read the manifest; the final manifest then lists every file.
    write_json(out / "manifest.json", manifest_now())
    make_figures(out)
    write_report(out)
    write_json(out / "manifest.json", manifest_now())
    log(f"[{season}] finished in {time.perf_counter() - t0:.0f} s -> {out}")
    return out


def long_prediction_frame(season, dataset, quantity, meta, arr, layout, calibration):
    targets = layout["target_buses"]
    n_rows, n_buses = arr["mean"].shape
    measured = set(layout["measured_buses"])

    def tile(values):
        return np.repeat(np.asarray(values), n_buses)

    frame = pd.DataFrame({
        "season": season,
        "dataset": dataset,
        "model": "gp",
        "timestamp": tile(meta["timestamp"].astype(str).to_numpy()),
        "simbench_step": tile(meta["simbench_step"].astype(np.int32).to_numpy()),
        "date": tile(meta["date"].astype(str).to_numpy()),
        "day_of_year": tile(meta["day_of_year"].astype(np.int16).to_numpy()),
        "step_in_day": tile(meta["step_in_day"].astype(np.int16).to_numpy()),
        "bus": np.tile(np.asarray(targets, dtype=np.int16), n_rows),
        "bus_name": np.tile(np.asarray([layout["bus_names"][b] for b in targets], dtype=object), n_rows),
        "measured_flag": np.tile(np.asarray([b in measured for b in targets]), n_rows),
        "quantity": quantity,
        "y_true": arr["y"].ravel(),
        "mean": arr["mean"].ravel(),
        "std_raw": arr["std_raw"].ravel(),
    })
    if calibration is not None:
        frame["std_cal_global"] = arr[UNCERTAINTY_GLOBAL].ravel()
        frame["std_cal_per_bus"] = arr[UNCERTAINTY_BUS].ravel()
        frame["calibration_model"] = calibration["selected"]
        frame["a_cal"] = np.tile(calibration["a_selected"], n_rows)
        frame["std_cal"] = arr["std_cal"].ravel()
        frame["z_raw"] = (frame["y_true"] - frame["mean"]) / frame["std_raw"]
        frame["z_cal"] = (frame["y_true"] - frame["mean"]) / frame["std_cal"]
    return frame


def build_manifest(season, split, layout, gt_report, angle_reference, input_columns, calibration,
                   correlation_summaries, fit_records, out, reproduction, seconds):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    return {
        "result_format_version": RESULT_FORMAT_VERSION,
        "package_version": __version__,
        "season": season,
        "network": NETWORK,
        "source": {"repository": SOURCE_REPOSITORY, "branch": SOURCE_BRANCH, "commit": SOURCE_COMMIT,
                   "access": "read only; reproduced, never modified"},
        "split": {
            "original_training_days": split["original_training_days"],
            "training_days": split["training_days"],
            "calibration_days": split["calibration_days"],
            "test_days": split["test_days"],
            "calibration_day_rule": "block centre: 30 chronologically ordered training days in 5 blocks of 6, "
                                    "lower-middle day of each block",
            "n_calibration_days": N_CALIBRATION_DAYS,
            "noise_seeds": {"train": TRAIN_NOISE_SEED, "calibration": CALIBRATION_NOISE_SEED, "test": TEST_NOISE_SEED},
            "calibration_noise_note": "calibration days keep the noisy inputs they have as original training days",
        },
        "measurement_setup": {"sensor_ratio": SENSOR_RATIO, "sensor_seed": SENSOR_SEED,
                              "measurements": MEASUREMENTS, "use_measurement_noise": USE_MEASUREMENT_NOISE,
                              "input_columns": input_columns},
        "reference_buses": [{"bus": b, "simbench_name": layout["bus_names"][b]} for b in layout["reference_buses"]],
        "measured_buses": layout["measured_buses"],
        "bus_order": [{"position": i, "bus": b, "simbench_name": layout["bus_names"][b], "measured": b in measured}
                      for i, b in enumerate(targets)],
        "bus_order_note": "output order of both GPs and row/column order of both correlation matrices",
        "evaluation_scopes": {"unmeasured_only": layout["unmeasured_buses"], "all_predicted_buses": targets},
        "ground_truth": {k: gt_report[k] for k in ("schema_version", "n_season_timesteps", "n_season_days",
                                                   "step_blocks", "powerflow_init", "calculate_voltage_angles",
                                                   "pandapower_version", "simbench_version")},
        "angle_reference": {**{k: angle_reference[k] for k in ("theta_offset_degree", "transformer_shift_degree",
                                                               "sign", "convention")},
                            "definition": "va_rel_degree = va_degree - theta_offset_degree"},
        "model": {
            "class": "PerOutputNoiseDSSEGaussianProcess / PerOutputNoiseGP (ported unchanged from PhI-GPR)",
            "noise_model": NOISE_MODEL,
            "kernel": "ScaleKernel(RBFKernel) shared by all 43 outputs + one learned noise level w_i per output",
            "alpha": GPR_ALPHA,
            "initialization": "warm start from the shared-kernel GP fitted on the same 25 training days",
            "fits": fit_records,
        },
        "calibration": {
            "method": "Gaussian variance scaling sigma_cal = a_i sigma (means unchanged)",
            "models": ["global", "per_bus (empirical-Bayes shrinkage of log a_i^2 towards global)"],
            "selection_rule": f"leave-one-calibration-day-out NLPD, per_bus only if gain > {PER_BUS_SELECTION_SE} SE",
            "selected": {q: calibration[q]["selected"] for q in TARGETS},
            "a_global": {q: calibration[q]["summary"]["a_global"] for q in TARGETS},
        },
        "covariance": {
            "method": "Ledoit-Wolf shrinkage of calibrated standardized residual correlation; intensity floored by "
                      "leave-one-day-out CV; eigenvalue floor; unit diagonal",
            "joint_predictive_covariance": "Sigma_t = D_t C D_t, D_t = diag(std_cal)",
            "cv_grid": [CORRELATION_CV_GRID[0], CORRELATION_CV_GRID[-1], len(CORRELATION_CV_GRID)],
            "summaries": correlation_summaries,
        },
        "scores": {"gaussian_95_multiplier": GAUSSIAN_95_MULTIPLIER, "coverage_levels": list(COVERAGE_LEVELS),
                   "energy_score_samples": ENERGY_SCORE_SAMPLES, "variogram_order": VARIOGRAM_ORDER,
                   "propagation_samples": PROPAGATION_SAMPLES, "random_seed": RANDOM_SEED},
        "units": UNITS,
        "reproduction": reproduction,
        "runtime_seconds": seconds,
        "package_versions": package_versions(),
        **git_state(),
        "files": files,
    }


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", default="winter")
    parser.add_argument("--reference-results", default=None)
    args = parser.parse_args()
    run_season(args.season, reference_results=args.reference_results)
    print(json.dumps({"done": args.season}))
