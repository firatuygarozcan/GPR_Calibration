"""Import of Model B from ``experiment/two-stage-residual-gp`` and verification of its compatibility.

The source files are read from the source commit's git objects (not from a
working tree), their hashes are checked, the calibration/test inputs are rebuilt
on this branch with the source procedure, and the stored targets and GPR
predictions are reproduced from the checkpoint. Only the Model B arrays needed
here are extracted into the experiment directory.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess

import numpy as np
import pandas as pd

from ..config import NETWORK, REPO_ROOT, TEST_BATCH_DAYS, TEST_NOISE_SEED, TRAIN_NOISE_SEED
from ..dataset import VOLTAGE, state_matrices, target_column
from ..ground_truth import build_season_ground_truth, load_season_payload
from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..network import experiment_layout, load_network
from ..physics import YbusModel
from ..provenance import write_json
from ..timeline import block_centre_days, seasonal_train_test_split
from .config import (
    EXPECTED_ZERO_INJECTION_BUSES,
    MEAN_ATOL,
    N_CALIBRATION_DAYS,
    REPRESENTATIVE_DAY_RANKS,
    REPRESENTATIVE_DAYS,
    SEASON,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    SOURCE_DIR,
    SOURCE_FILES,
    VARIANCE_RTOL,
    ZI_SHA256,
    ZI_SOURCE_COMMIT,
)
from .zero_injection import (
    apply_zero_injection_inputs,
    check_zero_injection_inputs,
    identify_zero_injection_buses,
    verify_against_powerflow,
)

ARRAY_KEYS = ("y", "mu", "var", "var_latent", "day", "step", "bus_order")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with open(path, "rb") as file:
        return sha256_bytes(file.read())


def source_blob(name):
    """Bytes of a source file at SOURCE_COMMIT."""
    path = f"{SOURCE_DIR}/{SOURCE_FILES[name]}"
    return subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{SOURCE_COMMIT}:{path}"],
                          check=True, capture_output=True).stdout


def rebuild_split(season=SEASON):
    """Original 30/61 split; 30 training days -> 15 GP1 days + 15 calibration days (block centres)."""
    original = seasonal_train_test_split(366)[season]
    ordered = [int(d) for d in original["training_days"]]
    calibration = block_centre_days(ordered, N_CALIBRATION_DAYS)
    gp1 = [d for d in ordered if d not in set(calibration)]
    return {"gp1_days": gp1, "calibration_days": [int(d) for d in calibration],
            "test_days": [int(d) for d in original["test_days"]]}


def _predict_batched(model, X, meta, batch_days=TEST_BATCH_DAYS):
    """Physical-unit mean, latent and predictive variance in 7-day batches (as the source)."""
    s, ybar = np.asarray(model.y_train_std_, float), np.asarray(model.y_train_mean_, float)
    days = meta["day"].astype(int).to_numpy()
    unique = list(dict.fromkeys(days.tolist()))
    mean, latent, predictive = [], [], []
    for start in range(0, len(unique), batch_days):
        rows = np.isin(days, unique[start:start + batch_days])
        m, lat, pred = model.predict_normalized(X.loc[rows])
        mean.append(s * m + ybar)
        latent.append(lat * s ** 2)
        predictive.append(pred * s ** 2)
    return np.vstack(mean), np.vstack(latent), np.vstack(predictive)


def _build_set(net, layout, theta_offset, days, seed, zi_buses):
    d = state_matrices(net, NETWORK, layout, days, seed, theta_offset)
    X, _ = apply_zero_injection_inputs(d["X"], d["X_clean"], zi_buses, layout["measured_buses"])
    check_zero_injection_inputs(X, zi_buses)
    columns = [target_column(VOLTAGE, b) for b in layout["target_buses"]]
    return X, d["Y"][VOLTAGE][columns], d["meta"]


def _require(condition, message, checks, key, value=True):
    checks[key] = value
    if not condition:
        raise RuntimeError(message)


def import_and_verify(out, log=print):
    """Verify the source artifacts against this branch; write the extracted Model B arrays."""
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    checks, hashes = {}, {}

    # 1. Source files and hashes ------------------------------------------------
    blobs = {name: source_blob(name) for name in SOURCE_FILES}
    hashes = {name: sha256_bytes(data) for name, data in blobs.items()}
    frozen = json.loads(blobs["frozen_record"])
    manifest = json.loads(blobs["manifest"])
    _require(hashes["checkpoint"] == frozen["checkpoints"]["gp1"]["per_output"]["sha256"],
             "Checkpoint hash differs from the source frozen record.", checks, "checkpoint_hash_matches_frozen_record")
    _require(hashes["frozen_record"] == manifest["frozen_record_sha256"],
             "Frozen record hash differs from the source manifest.", checks, "frozen_record_hash_matches_manifest")
    with open(REPO_ROOT / "src" / "gpr_calibration" / "student_t" / "zero_injection.py", "rb") as file:
        _require(sha256_bytes(file.read()) == ZI_SHA256, "zero_injection.py is not the e902c52 version.", checks,
                 "zero_injection_module_verbatim")
    checkpoint_path = inputs / "voltage_gp1_15days_per_output.pth"
    checkpoint_path.write_bytes(blobs["checkpoint"])
    (inputs / "source_frozen_record.json").write_bytes(blobs["frozen_record"])
    (inputs / "source_pooled_metrics.csv").write_bytes(blobs["pooled_metrics"])
    cal_src = np.load(io.BytesIO(blobs["calibration_arrays"]))
    test_src = np.load(io.BytesIO(blobs["test_arrays"]))

    # 2. Split ---------------------------------------------------------------------
    split = rebuild_split()
    src_split = frozen["split"]
    _require(split["gp1_days"] == src_split["gp1_days"] and split["calibration_days"] == src_split["residual_days"]
             and split["test_days"] == src_split["test_days"], "Rebuilt split differs from the source split.",
             checks, "split_identical")
    log(f"split: GP1 {split['gp1_days']} | calibration {split['calibration_days']} | {len(split['test_days'])} test days")

    # 3. Context, ZI buses, rebuilt inputs and targets ---------------------------------
    net = load_network(NETWORK)
    layout = experiment_layout(net)
    gt = build_season_ground_truth(net, NETWORK, SEASON)
    payload = load_season_payload(net, NETWORK, SEASON)
    theta_offset = float(gt["angle_reference"]["theta_offset_degree"])
    zi_buses, _ = identify_zero_injection_buses(net, layout["reference_buses"])
    zi_check = verify_against_powerflow(payload, zi_buses, YbusModel(net))
    _require(tuple(zi_buses) == EXPECTED_ZERO_INJECTION_BUSES and zi_check["passed"],
             f"Zero-injection buses {zi_buses} / power-flow check failed.", checks, "zero_injection_buses",
             [int(b) for b in zi_buses])
    _require(list(layout["measured_buses"]) == list(frozen["measured_buses"]), "Sensor placement differs.", checks,
             "sensor_placement_identical")
    bus_order = [int(b) for b in layout["target_buses"]]
    _require(bus_order == list(frozen["bus_order"]) == cal_src["bus_order"].tolist() == test_src["bus_order"].tolist(),
             "Bus order differs.", checks, "bus_order_identical")

    model = PerOutputNoiseDSSEGaussianProcess.load(checkpoint_path)
    _require(model.target_columns == [target_column(VOLTAGE, b) for b in bus_order],
             "Checkpoint target columns differ from the bus order.", checks, "checkpoint_targets_match_bus_order")
    zi_cols = [i for i, c in enumerate(frozen["input_columns"]) if c.startswith("zi_bus_")]
    _require(bool((model.model.train_x.numpy()[:, zi_cols] == 0.0).all()), "Known-zero columns non-zero in train_x.",
             checks, "checkpoint_known_zero_columns_zero")

    sets = {}
    for name, days, seed, src_prefix in (("calibration", split["calibration_days"], TRAIN_NOISE_SEED, "residual_days"),
                                         ("test", split["test_days"], TEST_NOISE_SEED, None)):
        X, Y, meta = _build_set(net, layout, theta_offset, days, seed, zi_buses)
        _require(list(X.columns) == list(frozen["input_columns"]), f"{name}: input columns differ.", checks,
                 f"{name}_input_columns_identical")
        mean, latent, predictive = _predict_batched(model, X, meta)
        if src_prefix:
            ref = {"y": cal_src[f"{src_prefix}_y"], "mu": cal_src[f"{src_prefix}_gp1_mean"],
                   "var": cal_src[f"{src_prefix}_gp1_v_pred"], "var_latent": cal_src[f"{src_prefix}_gp1_v_lat"],
                   "day": cal_src[f"{src_prefix}_day"], "step": cal_src[f"{src_prefix}_simbench_step"]}
        else:
            ref = {"y": test_src["y_true"], "mu": test_src["mean_B_C"], "var": test_src["var_B"],
                   "var_latent": test_src["var_lat_B"], "day": test_src["day"], "step": test_src["simbench_step"]}
        y = Y.to_numpy(float)
        _require(np.array_equal(y, ref["y"]), f"{name}: rebuilt targets differ from the stored targets.", checks,
                 f"{name}_targets_bit_identical")
        _require(np.array_equal(meta["day"].to_numpy(int), ref["day"]) and
                 np.array_equal(meta["simbench_step"].to_numpy(int), ref["step"]),
                 f"{name}: row order differs.", checks, f"{name}_row_order_identical")
        mean_diff = float(np.abs(mean - ref["mu"]).max())
        var_rel = float(np.max(np.abs(predictive - ref["var"]) / ref["var"]))
        lat_rel = float(np.max(np.abs(latent - ref["var_latent"]) / np.maximum(ref["var_latent"], 1e-300)))
        _require(mean_diff <= MEAN_ATOL and var_rel <= VARIANCE_RTOL and lat_rel <= VARIANCE_RTOL,
                 f"{name}: checkpoint does not reproduce the stored predictions ({mean_diff}, {var_rel}, {lat_rel}).",
                 checks, f"{name}_predictions_reproduced",
                 {"max_abs_mean_diff_pu": mean_diff, "max_rel_var_diff": var_rel, "max_rel_latent_var_diff": lat_rel,
                  "bit_identical_mean": bool(np.array_equal(mean, ref["mu"])),
                  "bit_identical_var": bool(np.array_equal(predictive, ref["var"]))})
        _require(bool(np.isfinite(ref["var"]).all() and (ref["var"] > 0).all()), f"{name}: non-positive variance.",
                 checks, f"{name}_variances_positive")
        arrays = {"y": ref["y"], "mu": ref["mu"], "var": ref["var"], "var_latent": ref["var_latent"],
                  "day": ref["day"], "step": ref["step"], "bus_order": np.asarray(bus_order)}
        path = inputs / f"model_b_{name}.npz"
        np.savez(path, **arrays)
        hashes[f"extracted_{name}"] = file_sha256(path)
        sets[name] = {"arrays": arrays, "X": X, "meta": meta}
        log(f"{name}: {len(days)} days, {y.shape[0]} timesteps; max |Δμ| {mean_diff:.2e} p.u., "
            f"max rel. Δσ² {var_rel:.2e}")

    # 4. Representative days (rule of the source experiment, test inputs only) ------------
    X, meta = sets["test"]["X"], sets["test"]["meta"]
    p_cols = [c for c in X.columns if c.startswith("bus_") and c.endswith("_p_mw")]
    daily = X[p_cols].sum(axis=1).groupby(meta["day"].astype(int).to_numpy()).mean().sort_values(kind="mergesort")
    rep = {k: int(daily.index[r]) for k, r in REPRESENTATIVE_DAY_RANKS.items()}
    _require(rep == REPRESENTATIVE_DAYS, f"Representative days {rep} differ from {REPRESENTATIVE_DAYS}.", checks,
             "representative_days_identical", rep)
    daily.rename("mean_summed_measured_p_mw").to_csv(inputs / "test_day_load_statistic.csv")

    provenance = {
        "source_branch": SOURCE_BRANCH, "source_commit": SOURCE_COMMIT, "source_directory": SOURCE_DIR,
        "source_files": {name: {"path": f"{SOURCE_DIR}/{SOURCE_FILES[name]}", "sha256": hashes[name]}
                         for name in SOURCE_FILES},
        "zero_injection_source_commit": ZI_SOURCE_COMMIT,
        "extracted": {name: {"file": f"inputs/model_b_{name}.npz", "sha256": hashes[f"extracted_{name}"],
                             "keys": list(ARRAY_KEYS)} for name in ("calibration", "test")},
        "copied": {"checkpoint": {"file": "inputs/voltage_gp1_15days_per_output.pth", "sha256": hashes["checkpoint"]},
                   "source_frozen_record": {"file": "inputs/source_frozen_record.json",
                                            "sha256": hashes["frozen_record"]},
                   "source_pooled_metrics": {"file": "inputs/source_pooled_metrics.csv",
                                             "sha256": hashes["pooled_metrics"]}},
        "split": split,
        "measured_buses": [int(b) for b in layout["measured_buses"]],
        "zero_injection_buses": [int(b) for b in zi_buses],
        "gp1_hyperparameters": model.model.hyperparameters(),
        "gp1_y_train_std": [float(v) for v in model.y_train_std_],
        "checks": checks,
    }
    write_json(inputs / "provenance.json", provenance)
    write_json(out / "validation" / "artifact_checks.json", checks)
    return provenance
