"""Two-stage residual-GP experiment (winter, |V|), in two stages.

Development stage (no test matrix is built):
  data and zero-injection inputs; GP1 on the 15 GP1 days (frozen); Model A on
  all 30 days; GP1 predictions and squared residuals on the 15 residual days;
  GP2 on those residuals; development diagnostics; checkpoints and the frozen
  record (hashes, variance floors, matching tolerances, selected buses).

Test stage:
  verifies the frozen checkpoints, loads them, builds the 61 test days,
  predicts A, B, C, validates and scores; figures, report, manifest.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from ..config import NETWORK, RESULTS_ROOT, TEST_NOISE_SEED, TRAIN_NOISE_SEED
from ..dataset import target_column
from ..ground_truth import build_season_ground_truth, load_season_payload
from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..network import experiment_layout, load_network
from ..physics import YbusModel
from ..pipeline import quiet_warnings
from ..provenance import git_state, package_versions, write_json
from ..timeline import build_simbench_timeline
from . import data as ds
from . import evaluation as ev
from . import models as md
from .config import (
    COVERAGE_LEVELS,
    EXPERIMENT,
    MATCH_DELTA_FACTOR,
    MODEL_A,
    MODEL_B,
    MODEL_C,
    MODEL_DESCRIPTIONS,
    QUANTITY,
    REPRESENTATIVE_DAY_RANK,
    RESULT_FORMAT_VERSION,
    SEASON,
    VARIANCE_FLOOR_W_MIN,
    checkpoint_directory,
    results_directory,
)
from .zero_injection import check_scaler_on_zero_columns

FROZEN_RECORD = "frozen_record.json"


def _sha256_text(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _context(season, log):
    quiet_warnings()
    net = load_network(NETWORK)
    layout = experiment_layout(net)
    gt_report = build_season_ground_truth(net, NETWORK, season)
    payload = load_season_payload(net, NETWORK, season)
    theta_offset = float(gt_report["angle_reference"]["theta_offset_degree"])
    split = ds.two_stage_split(season)
    zi_buses, zi_table, zi_check = ds.zero_injection_setup(net, layout, payload, YbusModel(net))
    log(f"[{season}] ZI buses {zi_buses} verified; GP1 days {split['gp1_days']}; residual days {split['residual_days']}")
    return {"net": net, "layout": layout, "gt_report": gt_report, "theta_offset": theta_offset, "split": split,
            "zi_buses": zi_buses, "zi_table": zi_table, "zi_check": zi_check}


def _day_frame(split, net):
    timeline = build_simbench_timeline(net)
    first = timeline.drop_duplicates("day_of_year").set_index("day_of_year")
    counts = timeline.groupby("day_of_year").size()
    roles = {**{d: "gp1_training" for d in split["gp1_days"]},
             **{d: "residual_gp2_training" for d in split["residual_days"]},
             **{d: "test" for d in split["test_days"]}}
    rows = []
    for day in split["all_days"]:
        date = pd.Timestamp(first.loc[day, "date"])
        rows.append({"day_of_year": int(day), "date": date.strftime("%Y-%m-%d"), "weekday": date.day_name(),
                     "is_weekend": bool(date.dayofweek >= 5), "role": roles[day],
                     "original_role": "train" if day in set(split["original_training_days"]) else "test",
                     "seed": TRAIN_NOISE_SEED if day in set(split["original_training_days"]) else TEST_NOISE_SEED,
                     "n_timesteps": int(counts.loc[day])})
    return pd.DataFrame(rows)


def _model_tables(models, layout):
    targets = layout["target_buses"]
    measured = set(layout["measured_buses"])
    hyper, noise, logs = [], [], []
    for name, model in models.items():
        summary = model.kernel_summary()
        summary.insert(0, "gp", name)
        summary["n_training_rows"] = int(model.model.train_x.shape[0])
        summary["n_inputs"] = int(model.model.train_x.shape[1])
        hyper.append(summary)
        table = model.noise_table()
        table.insert(0, "bus", targets)
        table.insert(0, "gp", name)
        table["simbench_name"] = [layout["bus_names"][b] for b in targets]
        table["measured_flag"] = [b in measured for b in targets]
        table["noise_variance_physical"] = model.noise_levels() * np.asarray(model.y_train_std_) ** 2
        noise.append(table)
        trace = model.optimization_frame()
        trace.insert(0, "gp", name)
        logs.append(trace)
    return pd.concat(hyper, ignore_index=True), pd.concat(noise, ignore_index=True), pd.concat(logs, ignore_index=True)


# ---------------------------------------------------------------------------
# Development stage
# ---------------------------------------------------------------------------


def run_development(season=SEASON, results_root=RESULTS_ROOT, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    ckpt = checkpoint_directory(season, Path(results_root))
    for sub in ("split", "zero_injection", "models", "development", "predictions", "validation", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ctx = _context(season, log)
    layout, split, zi = ctx["layout"], ctx["split"], ctx["zi_buses"]
    targets = layout["target_buses"]
    columns = [target_column(QUANTITY, b) for b in targets]

    sets = ds.development_data(ctx["net"], layout, ctx["theta_offset"], split, zi)
    checks = {"stage": "development"}
    checks["gp1_days_in_rows"] = ds.check_rows_belong(sets["gp1"], split["gp1_days"], "gp1")
    checks["residual_days_in_rows"] = ds.check_rows_belong(sets["residual"], split["residual_days"], "residual")
    checks["development30_days_in_rows"] = ds.check_rows_belong(sets["development30"], split["original_training_days"],
                                                                "development30")
    checks["no_test_day_in_development_rows"] = not (
        (ds.days_of(sets["gp1"]) | ds.days_of(sets["residual"]) | ds.days_of(sets["development30"]))
        & set(split["test_days"]))
    if not checks["no_test_day_in_development_rows"]:
        raise RuntimeError("A test day is in a development matrix.")
    checks["noise_realizations_gp1_equal_30day_rows"] = ds.check_noise_realizations(sets["gp1"], sets["development30"], "gp1")
    checks["noise_realizations_residual_equal_30day_rows"] = ds.check_noise_realizations(
        sets["residual"], sets["development30"], "residual")
    zi_rows, zi_info = [], {}
    for name in ("gp1", "residual", "development30"):
        frame, info = ds.zero_injection_input_report(sets[name], zi, layout["measured_buses"], name)
        zi_rows.append(frame)
        zi_info[name] = info
    input_columns = list(sets["gp1"]["X"].columns)
    for name in sets:
        if list(sets[name]["X"].columns) != input_columns or list(sets[name]["Y"].columns) != columns:
            raise RuntimeError(f"{name}: input or target columns differ.")
    checks["zero_injection_inputs"] = zi_info
    checks["bus_order_targets"] = columns == [f"bus_{b}_vm_pu" for b in targets]

    # ---------------------------------------------------------------- GP1 and Model A
    X1, Y1 = sets["gp1"]["X"], sets["gp1"]["Y"]
    gp1, _, gp1_seconds = md.fit_voltage_gp(X1, Y1, ckpt, md.GP1_TAG)
    log(f"[{season}] GP1 (15 days): {gp1.kernel_string()} ({gp1_seconds['total_fit_seconds']:.0f} s)")
    gp1_paths = md.voltage_checkpoint_paths(ckpt, md.GP1_TAG)
    gp1_hash_after_fit = md.file_sha256(gp1_paths["per_output"])
    XA, YA = sets["development30"]["X"], sets["development30"]["Y"]
    model_a, _, a_seconds = md.fit_voltage_gp(XA, YA, ckpt, md.MODEL_A_TAG)
    log(f"[{season}] Model A (30 days): {model_a.kernel_string()} ({a_seconds['total_fit_seconds']:.0f} s)")
    a_paths = md.voltage_checkpoint_paths(ckpt, md.MODEL_A_TAG)

    # ---------------------------------------------------------------- residuals on the held-out days
    Xr, Yr, meta_r = sets["residual"]["X"], sets["residual"]["Y"], sets["residual"]["meta"]
    gp1_res = md.predict_moments(gp1, Xr, meta_r)
    checks["gp1_moment_conversion_residual_days"] = md.check_predict_consistency(gp1, Xr, meta_r, gp1_res)
    y_res = Yr.to_numpy(float)
    Z = md.residual_frame(y_res, gp1_res["mean"], Xr.index, list(gp1.target_columns))
    if [c[: -len("_sq_error")] for c in Z.columns] != columns or list(gp1.target_columns) != columns:
        raise RuntimeError("Bus order of GP1 and residual targets differs from the layout.")

    # ---------------------------------------------------------------- GP2
    gp2, _, gp2_seconds = md.fit_residual_gp(Xr, Z, ckpt)
    log(f"[{season}] GP2 (residual days): {gp2.kernel_string()} ({gp2_seconds['total_fit_seconds']:.0f} s)")
    gp2_paths = md.gp2_checkpoint_paths(ckpt)
    if md.file_sha256(gp1_paths["per_output"]) != gp1_hash_after_fit:
        raise RuntimeError("GP1 checkpoint changed after GP2 training.")
    checks["gp1_checkpoint_unchanged_after_gp2"] = True

    # frozen GP1 reloaded from its checkpoint must reproduce the residual-day predictions bit for bit
    gp1_loaded = PerOutputNoiseDSSEGaussianProcess.load(gp1_paths["per_output"])
    reloaded = md.predict_moments(gp1_loaded, Xr, meta_r)
    checks["gp1_reloaded_identical_residual_day_mean"] = bool(np.array_equal(reloaded["mean"], gp1_res["mean"]))
    checks["gp1_reloaded_identical_residual_day_variance"] = bool(np.array_equal(reloaded["v_pred"], gp1_res["v_pred"]))
    if not (checks["gp1_reloaded_identical_residual_day_mean"] and checks["gp1_reloaded_identical_residual_day_variance"]):
        raise RuntimeError("Reloaded GP1 does not reproduce its predictions exactly.")
    checks["scaler_known_zero_columns"] = {
        name: check_scaler_on_zero_columns(m.scaler, input_columns, zi).to_dict("records")
        for name, m in (("gp1", gp1), ("model_a", model_a), ("gp2", gp2))}
    for name, m in (("gp1", gp1), ("model_a", model_a), ("gp2", gp2)):
        if list(m.input_columns) != input_columns:
            raise RuntimeError(f"{name}: input columns differ.")
    if list(gp2.target_columns) != list(Z.columns):
        raise RuntimeError("GP2 output order differs from the residual targets.")

    # ---------------------------------------------------------------- development diagnostics (no test data)
    floor = md.variance_floor(gp1)
    m2_res = md.predict_mean(gp2, Xr, meta_r)  # in-sample for GP2
    m2_gp1days = md.predict_mean(gp2, X1, sets["gp1"]["meta"])  # GP2 never saw these inputs
    floor_rows = [md.floor_summary(m2_res, floor, "residual_days_in_sample_for_gp2"),
                  md.floor_summary(m2_gp1days, floor, "gp1_days_out_of_sample_for_gp2")]
    rmse_dev = np.sqrt(Z.to_numpy(float).mean(axis=0))
    delta = MATCH_DELTA_FACTOR * rmse_dev
    measured = set(layout["measured_buses"])
    dev_rows = []
    v_c_res, _ = md.safeguarded_variance(m2_res, floor)
    zb = (y_res - gp1_res["mean"]) / np.sqrt(gp1_res["v_pred"])
    for j, bus in enumerate(targets):
        dev_rows.append({
            "bus": int(bus), "simbench_name": layout["bus_names"][bus], "measured_flag": bus in measured,
            "gp1_rmse_residual_days": float(rmse_dev[j]),
            "gp1_mean_abs_error_residual_days": float(np.abs(y_res[:, j] - gp1_res["mean"][:, j]).mean()),
            "gp1_bias_residual_days": float((gp1_res["mean"][:, j] - y_res[:, j]).mean()),
            "model_b_rms_sigma_residual_days": float(np.sqrt(gp1_res["v_pred"][:, j].mean())),
            "model_b_rms_z_residual_days": float(np.sqrt((zb[:, j] ** 2).mean())),
            "z_mean": float(Z.iloc[:, j].mean()), "z_median": float(Z.iloc[:, j].median()),
            "z_max_over_mean": float(Z.iloc[:, j].max() / Z.iloc[:, j].mean()),
            "gp2_m2_in_sample_min": float(m2_res[:, j].min()), "gp2_m2_in_sample_max": float(m2_res[:, j].max()),
            "gp2_m2_in_sample_cv": float(m2_res[:, j].std() / m2_res[:, j].mean()),
            "gp2_m2_gp1days_min": float(m2_gp1days[:, j].min()), "gp2_m2_gp1days_max": float(m2_gp1days[:, j].max()),
            "gp2_m2_gp1days_cv": float(m2_gp1days[:, j].std() / m2_gp1days[:, j].mean()),
            "model_c_rms_z_residual_days_in_sample": float(np.sqrt(((y_res[:, j] - gp1_res["mean"][:, j]) ** 2
                                                                    / v_c_res[:, j]).mean())),
            "variance_floor_pu2": float(floor[j]), "matching_delta_pu": float(delta[j]),
        })
    dev = pd.DataFrame(dev_rows)
    dev.to_csv(out / "development" / "bus_diagnostics.csv", index=False)
    pd.DataFrame(floor_rows).to_csv(out / "development" / "floor_activation.csv", index=False)

    unmeasured_dev = dev[~dev["measured_flag"]]
    measured_dev = dev[dev["measured_flag"]]
    representative_buses = {
        "unmeasured_largest_dev_rmse": int(unmeasured_dev.loc[unmeasured_dev["gp1_rmse_residual_days"].idxmax(), "bus"]),
        "unmeasured_smallest_dev_rmse": int(unmeasured_dev.loc[unmeasured_dev["gp1_rmse_residual_days"].idxmin(), "bus"]),
        "measured_largest_dev_rmse": int(measured_dev.loc[measured_dev["gp1_rmse_residual_days"].idxmax(), "bus"]),
    }

    # ---------------------------------------------------------------- exports
    days_frame = _day_frame(split, ctx["net"])
    days_frame.to_csv(out / "split" / "days.csv", index=False)
    zi_table = ctx["zi_table"].copy()
    zi_table["measured_flag"] = zi_table["bus"].isin(layout["measured_buses"])
    zi_table.to_csv(out / "zero_injection" / "bus_inventory.csv", index=False)
    write_json(out / "zero_injection" / "verification.json", {
        "zero_injection_buses": [{"bus": b, "simbench_name": layout["bus_names"][b],
                                  "measured": b in measured} for b in zi],
        "powerflow_check": ctx["zi_check"],
        "source": "two_stage/zero_injection.py = heteroscedastic/zero_injection.py @ e902c52 (byte-identical)",
    })
    sets["gp1"]["roles"].to_csv(out / "zero_injection" / "input_columns.csv", index=False)
    pd.concat(zi_rows, ignore_index=True).to_csv(out / "zero_injection" / "known_zero_input_checks.csv", index=False)
    hyper, noise, opt = _model_tables({"gp1_15days": gp1, "modelA_30days": model_a, "gp2_residual": gp2}, layout)
    hyper.to_csv(out / "models" / "hyperparameters.csv", index=False)
    noise.to_csv(out / "models" / "per_output_noise.csv", index=False)
    opt.to_csv(out / "models" / "optimization_log.csv", index=False)
    np.savez_compressed(
        out / "predictions" / "development_arrays.npz",
        bus_order=np.asarray(targets), residual_days_day=meta_r["day"].astype(int).to_numpy(),
        residual_days_simbench_step=meta_r["simbench_step"].astype(int).to_numpy(),
        residual_days_y=y_res, residual_days_gp1_mean=gp1_res["mean"], residual_days_gp1_v_pred=gp1_res["v_pred"],
        residual_days_gp1_v_lat=gp1_res["v_lat"], residual_days_z=Z.to_numpy(float),
        residual_days_gp2_mean_in_sample=m2_res,
        gp1_days_day=sets["gp1"]["meta"]["day"].astype(int).to_numpy(),
        gp1_days_gp2_mean=m2_gp1days, variance_floor=floor, matching_delta=delta)

    runtime = {"gp1_fit": gp1_seconds, "model_a_fit": a_seconds, "gp2_fit": gp2_seconds,
               "development_stage_seconds": time.perf_counter() - t0}
    protocol = Path(results_root) / EXPERIMENT / "PROTOCOL.md"
    frozen = {
        "experiment": EXPERIMENT, "result_format_version": RESULT_FORMAT_VERSION, "season": season,
        "frozen_before_test_data_was_built": True,
        "protocol_sha256": _sha256_text(protocol),
        "split": split,
        "zero_injection_buses": zi,
        "input_columns": input_columns,
        "bus_order": [int(b) for b in targets],
        "measured_buses": [int(b) for b in layout["measured_buses"]],
        "checkpoints": {
            "gp1": {k: {"file": p.name, "sha256": md.file_sha256(p)} for k, p in gp1_paths.items()},
            "model_a": {k: {"file": p.name, "sha256": md.file_sha256(p)} for k, p in a_paths.items()},
            "gp2": {k: {"file": p.name, "sha256": md.file_sha256(p)} for k, p in gp2_paths.items()},
        },
        "variance_floor": {"w_min": VARIANCE_FLOOR_W_MIN, "definition": "v_floor_i = w_min * s1_i^2",
                           "s1": [float(v) for v in gp1.y_train_std_], "v_floor_pu2": [float(v) for v in floor]},
        "matching": {"delta_factor": MATCH_DELTA_FACTOR, "rmse_dev_pu": [float(v) for v in rmse_dev],
                     "delta_pu": [float(v) for v in delta]},
        "representative_buses": representative_buses,
        "representative_day_rule": {"statistic": "daily mean of the summed noisy measured P inputs (bus_*_p_mw)",
                                    "ranks": REPRESENTATIVE_DAY_RANK},
        "development_floor_activation": floor_rows,
        "runtime_development": runtime,
        **{f"git_{k}": v for k, v in git_state().items()},
    }
    write_json(out / FROZEN_RECORD, frozen)
    write_json(out / "validation" / "development_checks.json", checks)
    log(f"[{season}] development stage done in {time.perf_counter() - t0:.0f} s; frozen record written")
    return out


# ---------------------------------------------------------------------------
# Test stage
# ---------------------------------------------------------------------------


def _load_frozen(out, ckpt):
    with open(out / FROZEN_RECORD, encoding="utf-8") as file:
        frozen = json.load(file)
    for gp, files in frozen["checkpoints"].items():
        for part, info in files.items():
            if md.file_sha256(ckpt / info["file"]) != info["sha256"]:
                raise RuntimeError(f"Checkpoint {info['file']} differs from the frozen record.")
    return frozen


def _timed(function, *args):
    start = time.perf_counter()
    value = function(*args)
    return value, time.perf_counter() - start


def representative_days(test, ranks=REPRESENTATIVE_DAY_RANK):
    X = test["X"]
    p_cols = [c for c in X.columns if c.startswith("bus_") and c.endswith("_p_mw")]
    total = X[p_cols].sum(axis=1)
    daily = total.groupby(test["meta"]["day"].astype(int).to_numpy()).mean().sort_values(kind="mergesort")
    return {name: int(daily.index[rank]) for name, rank in ranks.items()}, daily


def run_test(season=SEASON, results_root=RESULTS_ROOT, verbose=True, presentation=True):
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    ckpt = checkpoint_directory(season, Path(results_root))
    for sub in ("metrics", "predictions", "validation", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    frozen = _load_frozen(out, ckpt)
    protocol = Path(results_root) / EXPERIMENT / "PROTOCOL.md"
    if _sha256_text(protocol) != frozen["protocol_sha256"]:
        raise RuntimeError("PROTOCOL.md changed after the development stage was frozen.")
    ctx = _context(season, log)
    layout, split, zi = ctx["layout"], ctx["split"], ctx["zi_buses"]
    if split != frozen["split"] or list(zi) != frozen["zero_injection_buses"]:
        raise RuntimeError("Split or ZI buses differ from the frozen record.")
    targets = layout["target_buses"]
    if [int(b) for b in targets] != frozen["bus_order"]:
        raise RuntimeError("Bus order differs from the frozen record.")
    columns = [target_column(QUANTITY, b) for b in targets]

    gp1 = PerOutputNoiseDSSEGaussianProcess.load(ckpt / frozen["checkpoints"]["gp1"]["per_output"]["file"])
    model_a = PerOutputNoiseDSSEGaussianProcess.load(ckpt / frozen["checkpoints"]["model_a"]["per_output"]["file"])
    gp2 = PerOutputNoiseDSSEGaussianProcess.load(ckpt / frozen["checkpoints"]["gp2"]["per_output"]["file"])
    floor = np.asarray(frozen["variance_floor"]["v_floor_pu2"], float)
    if not np.array_equal(floor, md.variance_floor(gp1)):
        raise RuntimeError("Variance floor differs from the frozen GP1.")
    delta = np.asarray(frozen["matching"]["delta_pu"], float)

    test = ds.test_data(ctx["net"], layout, ctx["theta_offset"], split, zi)
    checks = {"stage": "test"}
    checks["test_days_in_rows"] = ds.check_rows_belong(test, split["test_days"], "test")
    checks["test_days_equal_original_61"] = sorted(split["test_days"]) == sorted(ds.days_of(test)) and len(split["test_days"]) == 61
    zi_frame, zi_info = ds.zero_injection_input_report(test, zi, layout["measured_buses"], "test")
    zi_frame.to_csv(out / "validation" / "test_known_zero_input_checks.csv", index=False)
    checks["zero_injection_inputs_test"] = zi_info
    if list(test["X"].columns) != frozen["input_columns"] or list(test["Y"].columns) != columns:
        raise RuntimeError("Test inputs or targets have a different column order.")
    for name, m in (("gp1", gp1), ("model_a", model_a), ("gp2", gp2)):
        if list(m.input_columns) != frozen["input_columns"]:
            raise RuntimeError(f"{name}: input columns differ from the test inputs.")
    # Training rows of each checkpoint are exactly the rows of its own days (rebuilt development sets).
    dev_sets = ds.development_data(ctx["net"], layout, ctx["theta_offset"], split, zi)
    for name, m, key in (("gp1", gp1, "gp1"), ("model_a", model_a, "development30"), ("gp2", gp2, "residual")):
        expected = m.scaler.transform(dev_sets[key]["X"])
        checks[f"{name}_training_rows_are_its_own_days"] = bool(np.array_equal(m.model.train_x.numpy(), expected))
        if not checks[f"{name}_training_rows_are_its_own_days"]:
            raise RuntimeError(f"{name}: training rows are not exactly the rows of its own days.")
    X, meta = test["X"], test["meta"]
    y = test["Y"].to_numpy(float)
    days = meta["day"].astype(int).to_numpy()

    a_mom, a_time = _timed(md.predict_moments, model_a, X, meta)
    b_mom, b_time = _timed(md.predict_moments, gp1, X, meta)
    m2, gp2_time = _timed(md.predict_mean, gp2, X, meta)
    checks["model_a_moment_conversion"] = md.check_predict_consistency(model_a, X, meta, a_mom)
    checks["gp1_moment_conversion"] = md.check_predict_consistency(gp1, X, meta, b_mom)
    var_c, active = md.safeguarded_variance(m2, floor)
    mu_b = b_mom["mean"]
    mu_c = b_mom["mean"]  # the same frozen GP1 mean, by construction
    checks["means_B_C_bit_identical"] = bool(np.array_equal(mu_b, mu_c))
    preds = {MODEL_A: (a_mom["mean"], np.sqrt(a_mom["v_pred"])),
             MODEL_B: (mu_b, np.sqrt(b_mom["v_pred"])),
             MODEL_C: (mu_c, np.sqrt(var_c))}
    for name, (mu, sd) in preds.items():
        ok = bool(np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all())
        checks[f"model_{name}_finite_positive"] = ok
        if not ok:
            raise RuntimeError(f"Model {name}: non-finite or non-positive predictions.")
    checks["model_C_floor"] = md.floor_summary(m2, floor, "test")
    checks["model_C_min_variance_over_floor"] = float((var_c / floor[None, :]).min())
    write_json(out / "validation" / "test_checks.json", checks)
    log(f"[{season}] test predictions done; floor active for {int(active.sum())} of {active.size}")

    # ---------------------------------------------------------------- predictions export
    np.savez_compressed(out / "predictions" / "test_predictions.npz",
                        bus_order=np.asarray(targets), day=days,
                        simbench_step=meta["simbench_step"].astype(int).to_numpy(),
                        step_in_day=meta["step_in_day"].astype(int).to_numpy(), y_true=y,
                        mean_A=a_mom["mean"], var_A=a_mom["v_pred"], var_lat_A=a_mom["v_lat"],
                        mean_B_C=mu_b, var_B=b_mom["v_pred"], var_lat_B=b_mom["v_lat"],
                        gp2_mean=m2, var_C=var_c, floor_active_C=active, variance_floor=floor)
    n, nb = y.shape
    long = pd.DataFrame({
        "day_of_year": np.repeat(days, nb).astype(np.int16),
        "simbench_step": np.repeat(meta["simbench_step"].astype(np.int32).to_numpy(), nb),
        "step_in_day": np.repeat(meta["step_in_day"].astype(np.int16).to_numpy(), nb),
        "bus": np.tile(np.asarray(targets, np.int16), n),
        "measured_flag": np.tile(np.asarray([b in set(layout["measured_buses"]) for b in targets]), n),
        "y_true": y.ravel(), "mean_A": a_mom["mean"].ravel(), "std_A": preds[MODEL_A][1].ravel(),
        "mean_B_C": mu_b.ravel(), "std_B": preds[MODEL_B][1].ravel(), "std_C": preds[MODEL_C][1].ravel(),
        "gp2_mean_raw": m2.ravel(), "floor_active_C": active.ravel(),
    })
    long.to_parquet(out / "predictions" / "test_predictions.parquet", index=False, compression="zstd")

    # ---------------------------------------------------------------- metrics
    met = out / "metrics"
    pooled = ev.pooled_table(preds, y, layout)
    if active.any():
        pooled = pd.concat([pooled, ev.pooled_table(preds, y, layout, mask=active,
                                                    subset_label="excluding_C_floor_active")], ignore_index=True)
    pooled.to_csv(met / "pooled_metrics.csv", index=False)
    reliability = ev.reliability_table(preds, y, layout)
    reliability.to_csv(met / "reliability.csv", index=False)
    bus = ev.bus_table(preds, y, layout)
    bus.to_csv(met / "bus_metrics.csv", index=False)
    daily = ev.daily_table(preds, y, days, layout)
    daily.to_csv(met / "daily_metrics.csv", index=False)
    cal_summary = ev.calibration_summary(bus, daily, preds, y, days, layout)
    cal_summary.to_csv(met / "calibration_summary.csv", index=False)
    boot = ev.bootstrap_differences(preds, y, days, layout)
    boot.to_csv(met / "bootstrap_differences.csv", index=False)
    wins = ev.bus_wins(bus, layout)
    wins.to_csv(met / "bus_wins.csv", index=False)
    temporal = ev.temporal_table(preds, y, layout)
    temporal.to_csv(met / "temporal_bus.csv", index=False)
    temporal_sum = ev.temporal_summary(temporal, layout)
    temporal_sum.to_csv(met / "temporal_summary.csv", index=False)
    curves, curve_summary = ev.calibration_curves(preds, y, layout)
    curves.to_csv(met / "calibration_curves.csv", index=False)
    curve_summary.to_csv(met / "calibration_curve_summary.csv", index=False)
    log(f"[{season}] marginal metrics done ({time.perf_counter() - t0:.0f} s)")
    matched_bus, matched_pooled = ev.matched_analysis(preds, y, days, layout, delta)
    matched_bus.to_csv(met / "matched_pairs_bus.csv", index=False)
    matched_pooled.to_csv(met / "matched_pairs_pooled.csv", index=False)
    log(f"[{season}] matched-prediction analysis done ({time.perf_counter() - t0:.0f} s)")
    rep_days, daily_load = representative_days(test)
    daily_load.rename("mean_summed_measured_p_mw").to_csv(met / "test_day_load_statistic.csv")
    runtime = {
        "development": frozen["runtime_development"],
        "test_inference_seconds": {"model_A": a_time, "gp1_for_B_and_C": b_time, "gp2_for_C": gp2_time,
                                   "model_B_total": b_time, "model_C_total": b_time + gp2_time},
        "n_test_rows": int(n), "n_buses": int(nb),
        "hardware_note": "4-vCPU cloud container, CPU only, float64",
    }
    write_json(met / "runtime.json", runtime)

    def manifest_now():
        return {
            "experiment": EXPERIMENT, "result_format_version": RESULT_FORMAT_VERSION, "package_version": __version__,
            "season": season, "quantity": QUANTITY, "models": MODEL_DESCRIPTIONS,
            "coverage_levels": list(COVERAGE_LEVELS), "representative_days": rep_days,
            "representative_buses": frozen["representative_buses"],
            "frozen_record_sha256": md.file_sha256(out / FROZEN_RECORD),
            "test_stage_seconds": time.perf_counter() - t0,
            "package_versions": package_versions(), **git_state(),
            "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"),
        }

    write_json(out / "manifest.json", manifest_now())  # results are complete before the presentation layer
    if presentation:
        from .figures import make_figures
        from .report import write_report

        make_figures(out, rep_days)
        write_report(out)
        write_json(out / "manifest.json", manifest_now())
    log(f"[{season}] test stage finished in {time.perf_counter() - t0:.0f} s -> {out}")
    return out


def rebuild_presentation(season=SEASON, results_root=RESULTS_ROOT):
    """Figures and REPORT.md from the exported files (no model is fitted or evaluated)."""
    from .figures import make_figures
    from .report import write_report

    out = results_directory(season, Path(results_root))
    make_figures(out)
    report = write_report(out)
    with open(out / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    manifest["files"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                               if p.is_file() and p.name != "manifest.json")
    write_json(out / "manifest.json", manifest)
    return report
