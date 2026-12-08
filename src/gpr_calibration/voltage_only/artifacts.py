"""Context, data sets and the verified import of Model A (the unconstrained 15-day GP1 of the two-stage experiment).

Source files are read from the git objects of the source commit. Their hashes are checked, the
training, calibration and test inputs are rebuilt with the unchanged two-stage code, and the stored
Model A predictions are reproduced from the checkpoint before anything else is done. The voltage-only inputs of
Models B-E are the 13 noisy |V| columns of the same input matrices (same rows, same noise realizations).
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess

import numpy as np

from ..config import NETWORK, REPO_ROOT
from ..dataset import target_column
from ..ground_truth import build_season_ground_truth, load_season_payload
from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..network import experiment_layout, load_network
from ..physics import YbusModel
from ..pipeline import quiet_warnings
from ..two_stage import data as ds
from ..two_stage import models as md
from ..two_stage.config import QUANTITY, REPRESENTATIVE_DAY_RANK
from .preprocessing import voltage_columns
from .config import (
    MEAN_ATOL,
    REPRESENTATIVE_BUSES,
    REPRESENTATIVE_CALIBRATION_RANK,
    REPRESENTATIVE_TEST_DAYS,
    SEASON,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    SOURCE_DIR,
    SOURCE_FILES,
    VARIANCE_RTOL,
)

ZI_SOURCE_SHA256 = "5c8d5dab0fafa5c1d4a7dadd79e87652d5af7616fcc05c876836e29fe1c1dd8d"  # e902c52 zero_injection.py
ARRAY_KEYS = ("y", "mu", "var", "var_latent", "day", "step", "bus_order")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def source_blob(name):
    path = f"{SOURCE_DIR}/{SOURCE_FILES[name]}"
    return subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{SOURCE_COMMIT}:{path}"],
                          check=True, capture_output=True).stdout


def context(log=print):
    """Network, layout, split, verified ZI buses and the rebuilt training, calibration and test sets."""
    quiet_warnings()
    net = load_network(NETWORK)
    layout = experiment_layout(net)
    gt = build_season_ground_truth(net, NETWORK, SEASON)
    payload = load_season_payload(net, NETWORK, SEASON)
    theta_offset = float(gt["angle_reference"]["theta_offset_degree"])
    split = ds.two_stage_split(SEASON)
    zi_buses, _, zi_check = ds.zero_injection_setup(net, layout, payload, YbusModel(net))
    dev = ds.development_data(net, layout, theta_offset, split, zi_buses)
    test = ds.test_data(net, layout, theta_offset, split, zi_buses)
    ds.check_rows_belong(dev["gp1"], split["gp1_days"], "training")
    ds.check_rows_belong(dev["residual"], split["residual_days"], "calibration")
    ds.check_rows_belong(test, split["test_days"], "test")
    ds.check_noise_realizations(dev["gp1"], dev["development30"], "training")
    ds.check_noise_realizations(dev["residual"], dev["development30"], "calibration")
    sets = {"training": dev["gp1"], "calibration": dev["residual"], "test": test}
    v_columns = voltage_columns(sets["training"]["X"].columns)
    for name, data in sets.items():
        if voltage_columns(data["X"].columns) != v_columns:
            raise RuntimeError(f"{name}: |V| input columns differ.")
        data["X_v"] = data["X"][v_columns]
    if [int(c.split("_")[1]) for c in v_columns] != [int(b) for b in layout["measured_buses"]]:
        raise RuntimeError("The |V| input columns are not the 13 measured buses in layout order.")
    log(f"[{SEASON}] ZI buses {zi_buses}; training days {split['gp1_days']}; "
        f"calibration days {split['residual_days']}; {len(split['test_days'])} test days; "
        f"{len(v_columns)} |V| input columns")
    return {"net": net, "layout": layout, "split": split, "zi_buses": [int(b) for b in zi_buses],
            "zi_check": zi_check, "sets": sets, "voltage_columns": v_columns}


def _require(condition, message, checks, key, value=True):
    checks[key] = value
    if not condition:
        raise RuntimeError(message)


def load_statistic(data):
    """Daily mean of the summed noisy measured P inputs (day-selection statistic of the two-stage experiment)."""
    X, meta = data["X"], data["meta"]
    p_cols = [c for c in X.columns if c.startswith("bus_") and c.endswith("_p_mw")]
    return X[p_cols].sum(axis=1).groupby(meta["day"].astype(int).to_numpy()).mean().sort_values(kind="mergesort")


def representative_days(data, ranks=REPRESENTATIVE_DAY_RANK):
    """Days at the given ranks of the load statistic (ranks 0/30/60 of the test days by default)."""
    daily = load_statistic(data)
    return {k: int(daily.index[r]) for k, r in ranks.items()}, daily


def import_and_verify(out, ctx, log=print):
    """Verify the source model (Model A here) against this branch; copy its checkpoints, extract its predictions."""
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    checks = {}
    blobs = {name: source_blob(name) for name in SOURCE_FILES}
    hashes = {name: sha256_bytes(data) for name, data in blobs.items()}
    frozen = json.loads(blobs["frozen_record"])
    manifest = json.loads(blobs["manifest"])
    for part in ("per_output", "shared"):
        _require(hashes[f"checkpoint_{part}"] == frozen["checkpoints"]["gp1"][part]["sha256"],
                 f"{part} checkpoint hash differs from the source frozen record.", checks,
                 f"checkpoint_{part}_hash_matches_frozen_record")
    _require(hashes["frozen_record"] == manifest["frozen_record_sha256"],
             "Frozen record hash differs from the source manifest.", checks, "frozen_record_hash_matches_manifest")
    zi_path = REPO_ROOT / "src" / "gpr_calibration" / "two_stage" / "zero_injection.py"
    _require(sha256_bytes(zi_path.read_bytes()) == ZI_SOURCE_SHA256, "zero_injection.py is not the e902c52 version.",
             checks, "zero_injection_module_verbatim")
    paths = {"per_output": inputs / "voltage_gp1_15days_per_output.pth",
             "shared": inputs / "voltage_gp1_15days_shared.pth"}
    for part, path in paths.items():
        path.write_bytes(blobs[f"checkpoint_{part}"])
    (inputs / "source_frozen_record.json").write_bytes(blobs["frozen_record"])
    (inputs / "source_pooled_metrics.csv").write_bytes(blobs["pooled_metrics"])
    dev_src = np.load(io.BytesIO(blobs["development_arrays"]))
    test_src = np.load(io.BytesIO(blobs["test_arrays"]))

    layout, split = ctx["layout"], ctx["split"]
    _require(split == frozen["split"], "Split differs from the source split.", checks, "split_identical")
    _require(ctx["zi_buses"] == frozen["zero_injection_buses"], "ZI buses differ.", checks,
             "zero_injection_buses", ctx["zi_buses"])
    _require(bool(ctx["zi_check"]["passed"]), "ZI power-flow check failed.", checks, "zero_injection_powerflow_check")
    _require([int(b) for b in layout["measured_buses"]] == frozen["measured_buses"], "Sensor placement differs.",
             checks, "sensor_placement_identical")
    bus_order = [int(b) for b in layout["target_buses"]]
    _require(bus_order == frozen["bus_order"] == dev_src["bus_order"].tolist() == test_src["bus_order"].tolist(),
             "Bus order differs.", checks, "bus_order_identical")

    model = PerOutputNoiseDSSEGaussianProcess.load(paths["per_output"])
    columns = [target_column(QUANTITY, b) for b in bus_order]
    _require(list(model.target_columns) == columns, "Checkpoint targets differ from the bus order.", checks,
             "checkpoint_targets_match_bus_order")
    train = ctx["sets"]["training"]
    _require(list(train["X"].columns) == frozen["input_columns"] == list(model.input_columns),
             "Input columns differ.", checks, "input_columns_identical")
    _require(bool(np.array_equal(model.model.train_x.numpy(), model.scaler.transform(train["X"]))),
             "A was not trained on exactly the rebuilt training rows.", checks, "a_training_rows_are_rebuilt_rows")
    y_norm = (train["Y"].to_numpy(float) - model.y_train_mean_) / model.y_train_std_
    _require(bool(np.array_equal(model.model.train_y.numpy(), y_norm)), "A's training targets differ.", checks,
             "a_training_targets_are_rebuilt_targets")
    for name in ("training", "calibration", "test"):
        frame, _ = ds.zero_injection_input_report(ctx["sets"][name], ctx["zi_buses"], layout["measured_buses"], name)
        checks[f"{name}_known_zero_inputs_exactly_zero"] = bool((frame["n_exact_zero"] == frame["n_rows"]).all())

    extracted = {}
    for name, prefix in (("calibration", "residual_days"), ("test", None)):
        data = ctx["sets"][name]
        X, meta = data["X"], data["meta"]
        mom = md.predict_moments(model, X, meta)
        if prefix:
            ref = {"y": dev_src[f"{prefix}_y"], "mu": dev_src[f"{prefix}_gp1_mean"], "var": dev_src[f"{prefix}_gp1_v_pred"],
                   "var_latent": dev_src[f"{prefix}_gp1_v_lat"], "day": dev_src[f"{prefix}_day"],
                   "step": dev_src[f"{prefix}_simbench_step"]}
        else:
            ref = {"y": test_src["y_true"], "mu": test_src["mean_B_C"], "var": test_src["var_B"],
                   "var_latent": test_src["var_lat_B"], "day": test_src["day"], "step": test_src["simbench_step"]}
        y = data["Y"].to_numpy(float)
        _require(bool(np.array_equal(y, ref["y"])), f"{name}: targets differ from the stored targets.", checks,
                 f"{name}_targets_bit_identical")
        _require(bool(np.array_equal(meta["day"].to_numpy(int), ref["day"])
                      and np.array_equal(meta["simbench_step"].to_numpy(int), ref["step"])),
                 f"{name}: row order differs.", checks, f"{name}_row_order_identical")
        dm = float(np.abs(mom["mean"] - ref["mu"]).max())
        dv = float(np.max(np.abs(mom["v_pred"] - ref["var"]) / ref["var"]))
        dl = float(np.max(np.abs(mom["v_lat"] - ref["var_latent"]) / np.maximum(ref["var_latent"], 1e-300)))
        _require(dm <= MEAN_ATOL and dv <= VARIANCE_RTOL and dl <= VARIANCE_RTOL,
                 f"{name}: A does not reproduce its stored predictions.", checks, f"{name}_predictions_reproduced",
                 {"max_abs_mean_diff_pu": dm, "max_rel_var_diff": dv, "max_rel_latent_var_diff": dl,
                  "bit_identical": bool(np.array_equal(mom["mean"], ref["mu"]) and np.array_equal(mom["v_pred"], ref["var"]))})
        arrays = {**ref, "bus_order": np.asarray(bus_order)}
        path = inputs / f"model_a_{name}.npz"
        np.savez(path, **arrays)
        extracted[name] = {"file": f"inputs/{path.name}", "sha256": sha256_bytes(path.read_bytes()),
                           "keys": list(ARRAY_KEYS)}
        log(f"{name}: A reproduced (max |Δμ| {dm:.1e} p.u., max rel. Δσ² {dv:.1e})")

    rep, daily = representative_days(ctx["sets"]["test"])
    _require(rep == REPRESENTATIVE_TEST_DAYS, f"Representative days {rep} differ.", checks, "representative_days", rep)
    rep_cal, daily_cal = representative_days(ctx["sets"]["calibration"], REPRESENTATIVE_CALIBRATION_RANK)
    checks["representative_calibration_days"] = rep_cal
    _require(frozen["representative_buses"] == REPRESENTATIVE_BUSES,
             "Representative buses differ.", checks, "representative_buses", frozen["representative_buses"])
    daily.rename("mean_summed_measured_p_mw").to_csv(inputs / "test_day_load_statistic.csv")
    daily_cal.rename("mean_summed_measured_p_mw").to_csv(inputs / "calibration_day_load_statistic.csv")

    provenance = {
        "source_branch": SOURCE_BRANCH, "source_commit": SOURCE_COMMIT, "source_directory": SOURCE_DIR,
        "source_files": {n: {"path": f"{SOURCE_DIR}/{SOURCE_FILES[n]}", "sha256": hashes[n]} for n in SOURCE_FILES},
        "copied": {part: {"file": f"inputs/{p.name}", "sha256": hashes[f"checkpoint_{part}"]} for part, p in paths.items()},
        "extracted": extracted,
        "split": split, "zero_injection_buses": ctx["zi_buses"],
        "measured_buses": [int(b) for b in layout["measured_buses"]], "bus_order": bus_order,
        "input_columns": frozen["input_columns"],
        "matching_delta_pu": frozen["matching"]["delta_pu"],
        "representative_buses": frozen["representative_buses"], "representative_days": rep,
        "representative_calibration_days": rep_cal,
        "checks": checks,
    }
    return provenance
