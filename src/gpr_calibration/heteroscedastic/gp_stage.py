"""Stage 1: data, zero-injection inputs, the frozen |V| GPs and their variance decomposition.

Two per-output-noise GPs are fitted on the same 25 training days with the
unchanged PhI-GPR procedure (``pipeline.fit_gp``: shared-kernel fit, then the
per-output-noise fit warm-started from it):

* ``original_inputs``: the 39 original noisy inputs (historical reference A0;
  must reproduce the |V| GP of the calibration pilot);
* ``zi_inputs``: the zero-injection treated inputs (base GP of configurations
  A, B and C).

For every calibration and test timestep and target bus the stage stores, in
physical units (p.u. and p.u.^2): truth, predictive mean, latent variance
``v_lat`` (clipped at 0 as in the GP code) and the learned constant residual
variance ``w_i``. With ``s_i`` the training standard deviation of output ``i``
used by the GP's output normalization, ``v_phys = v_normalized * s_i**2``.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ..config import CALIBRATION_NOISE_SEED, NETWORK, OUTPUT_ROOT, TEST_BATCH_DAYS, TEST_NOISE_SEED, TRAIN_NOISE_SEED
from ..dataset import VOLTAGE, state_matrices, target_column
from ..ground_truth import build_season_ground_truth, load_season_payload, safe_name
from ..network import experiment_layout, load_network
from ..physics import YbusModel
from ..pipeline import fit_gp, quiet_warnings
from ..timeline import build_simbench_timeline, calibration_split, day_table
from .zero_injection import (
    apply_zero_injection_inputs,
    check_scaler_on_zero_columns,
    check_zero_injection_inputs,
    identify_zero_injection_buses,
    verify_against_powerflow,
)

QUANTITY = VOLTAGE
GP_VARIANTS = ("original_inputs", "zi_inputs")
DATASETS = ("calibration", "test")
SEEDS = {"train": TRAIN_NOISE_SEED, "calibration": CALIBRATION_NOISE_SEED, "test": TEST_NOISE_SEED}


def stage_directory(season):
    return OUTPUT_ROOT / safe_name(NETWORK) / "heteroscedastic" / season


def checkpoint_directory(season):
    return OUTPUT_ROOT / safe_name(NETWORK) / "models" / f"{season}_heteroscedastic"


def predict_decomposed(model, X, meta, batch_days=TEST_BATCH_DAYS):
    """Mean, latent variance and per-bus residual variance ``w_i`` in physical units.

    Same 7-day batching as the original pipeline. Also returns the total
    variance of ``model.predict`` for the consistency check.
    """
    days = meta["day"].astype(int).to_numpy()
    unique = list(dict.fromkeys(days.tolist()))
    s = np.asarray(model.y_train_std_, float)
    w = np.asarray(model.noise_levels(), float) * s ** 2
    means, latents, totals_reference = [], [], []
    for start in range(0, len(unique), batch_days):
        rows = np.isin(days, unique[start:start + batch_days])
        mean_n, latent_n, _ = model.predict_normalized(X.loc[rows])
        means.append(s[None, :] * mean_n + np.asarray(model.y_train_mean_)[None, :])
        latents.append(latent_n * s[None, :] ** 2)
        _, std = model.predict(X.loc[rows])
        totals_reference.append(std.to_numpy(float) ** 2)
    mean, latent, reference = np.vstack(means), np.vstack(latents), np.vstack(totals_reference)
    total = latent + w[None, :]
    deviation = float(np.max(np.abs(total - reference) / reference))
    if deviation > 1e-9:
        raise RuntimeError(f"Variance decomposition does not reproduce model.predict (rel. dev. {deviation:.2e}).")
    if not (np.isfinite(mean).all() and np.isfinite(latent).all() and (latent >= 0).all() and (w > 0).all()):
        raise RuntimeError("Non-finite or invalid GP moments.")
    return {"mean": mean, "v_lat": latent, "w": w, "decomposition_max_relative_deviation": deviation}


def build_data(season, log=print):
    quiet_warnings()
    net = load_network(NETWORK)
    layout = experiment_layout(net)
    gt_report = build_season_ground_truth(net, NETWORK, season)
    payload = load_season_payload(net, NETWORK, season)
    theta_offset = float(gt_report["angle_reference"]["theta_offset_degree"])
    split = calibration_split(season)
    zi_buses, zi_table = identify_zero_injection_buses(net, layout["reference_buses"])
    ybus = YbusModel(net)
    zi_check = verify_against_powerflow(payload, zi_buses, ybus)
    if not zi_check["passed"]:
        raise RuntimeError(f"Zero-injection verification failed: {zi_check}")
    log(f"[{season}] zero-injection buses {zi_buses} verified against {zi_check['n_timesteps']} power-flow steps")
    day_lists = {"train": split["training_days"], "calibration": split["calibration_days"], "test": split["test_days"]}
    data = {}
    roles = None
    for name, days in day_lists.items():
        d = state_matrices(net, NETWORK, layout, days, SEEDS[name], theta_offset)
        X_zi, roles = apply_zero_injection_inputs(d["X"], d["X_clean"], zi_buses, layout["measured_buses"])
        check_zero_injection_inputs(X_zi, zi_buses)
        data[name] = {"X_original": d["X"], "X_zi": X_zi, "X_clean": d["X_clean"],
                      "Y": d["Y"][QUANTITY], "meta": d["meta"]}
    timeline = build_simbench_timeline(net)
    return {"net": net, "layout": layout, "payload": payload, "split": split, "zi_buses": zi_buses,
            "zi_table": zi_table, "zi_check": zi_check, "input_roles": roles, "data": data,
            "days": day_table(split, timeline), "theta_offset": theta_offset, "gt_report": gt_report}


def fit_and_predict(context, season, log=print):
    layout = context["layout"]
    data = context["data"]
    targets = layout["target_buses"]
    columns = [target_column(QUANTITY, b) for b in targets]
    results = {}
    for variant in GP_VARIANTS:
        key = "X_original" if variant == "original_inputs" else "X_zi"
        X_train, Y_train = data["train"][key], data["train"]["Y"][columns]
        start = time.perf_counter()
        model, shared, seconds = fit_gp(X_train, Y_train, QUANTITY, checkpoint_directory(season), variant)
        log(f"[{season}/{variant}] {model.kernel_string()} ({time.perf_counter() - start:.0f} s)")
        scaler_check = None
        if variant == "zi_inputs":
            scaler_check = check_scaler_on_zero_columns(model.scaler, list(X_train.columns), context["zi_buses"])
        predictions = {}
        for dataset in DATASETS:
            out = predict_decomposed(model, data[dataset][key], data[dataset]["meta"])
            out["y"] = data[dataset]["Y"][columns].to_numpy(float)
            predictions[dataset] = out
        results[variant] = {
            "model": model,
            "predictions": predictions,
            "input_columns": list(X_train.columns),
            "hyperparameters": model.hyperparameters(),
            "kernel_summary": model.kernel_summary(),
            "noise_table": model.noise_table(),
            "optimizer_result": model.optimizer_result,
            "warm_start": model.warm_start,
            "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
            "y_train_std": np.asarray(model.y_train_std_, float),
            "y_train_mean": np.asarray(model.y_train_mean_, float),
            "fit_seconds": seconds,
            "scaler_check": scaler_check,
        }
    return results


def save_stage(context, results, season):
    directory = stage_directory(season)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for variant, res in results.items():
        for dataset, pred in res["predictions"].items():
            for name in ("y", "mean", "v_lat"):
                arrays[f"{variant}/{dataset}/{name}"] = pred[name]
        arrays[f"{variant}/w"] = res["predictions"]["test"]["w"]
        arrays[f"{variant}/y_train_std"] = res["y_train_std"]
    for dataset in DATASETS:
        meta = context["data"][dataset]["meta"]
        arrays[f"meta/{dataset}/day"] = meta["day"].astype(int).to_numpy()
        arrays[f"meta/{dataset}/simbench_step"] = meta["simbench_step"].astype(int).to_numpy()
        arrays[f"meta/{dataset}/step_in_day"] = meta["step_in_day"].astype(int).to_numpy()
    np.savez_compressed(directory / "gp_stage.npz", **arrays)
    for dataset in DATASETS:
        for key in ("X_original", "X_zi", "X_clean"):
            context["data"][dataset][key].to_parquet(directory / f"{dataset}_{key}.parquet")
        context["data"][dataset]["meta"].to_parquet(directory / f"{dataset}_meta.parquet")
    summary = {variant: {k: (v if not isinstance(v, (np.ndarray, pd.DataFrame)) else None)
                         for k, v in res.items() if k not in ("model", "predictions")}
               for variant, res in results.items()}
    with open(directory / "gp_stage.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=str)
    return directory


def load_stage(season):
    directory = stage_directory(season)
    with np.load(directory / "gp_stage.npz") as payload:
        return {k: payload[k] for k in payload.files}
