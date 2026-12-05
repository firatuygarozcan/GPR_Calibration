"""Development phase of one season (GP-training and variance-model days only).

1. Development power flow and datasets (``data.season_context`` with role
   ``development``; the test days are neither computed nor read).
2. Zero-injection treatment and the per-output-noise GP on the 25 training days
   (unchanged PhI-GPR procedure, ``pipeline.fit_gp``).
3. GP predictions on the 5 variance-model days, decomposed into mean, latent
   variance and the learned constant residual variance w0_i (physical units).
4. Protocol-v2 selection (``selection.run``) and final fits of B, C and D1 on
   all 5 days.
5. Operating-condition stratum thresholds from the development days.
6. ``frozen_models.json`` and the development tables, written under
   ``results/heteroscedastic_seasonal/<season>/development/``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from ... import __version__
from ...dataset import VOLTAGE, target_column
from ...pipeline import fit_gp, quiet_warnings
from ...provenance import git_state, package_versions, write_json
from .. import variance_model as vm
from ..gp_stage import predict_decomposed
from ..zero_injection import check_scaler_on_zero_columns
from . import data, isolation, paths, protocol
from . import selection as sel

GP_TAG = "zi_inputs_seasonal"


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=float))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _jsonable(value):
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    if isinstance(value, (np.floating,)):
        return _jsonable(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.to_dict("records"))
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def model_record(model, bus_ids):
    """Every learned parameter needed to recompute w_i(x) from raw development-range features."""
    spec = model.spec
    record = {"spec": _jsonable(spec.as_dict()), "intercept_c": _jsonable(model.c),
              "gamma": _jsonable(model.gamma) if model.gamma is not None else [],
              "delta": _jsonable(model.delta) if model.delta is not None else [],
              "optimizer": _jsonable({k: v for k, v in model.result.items()}), "bus_order": [int(b) for b in bus_ids]}
    if model.transform is not None:
        t = model.transform
        record["feature_transform"] = {"names": list(t.names), "center": _jsonable(t.center),
                                       "scale": _jsonable(t.scale), "low": _jsonable(t.low), "high": _jsonable(t.high)}
    else:
        record["feature_transform"] = None
    return record


def stratum_thresholds(conditions):
    q_load = np.quantile(conditions["true_total_load_mw"], protocol.STRATUM_QUANTILES["load_tertiles"])
    q_v = np.quantile(conditions["true_min_vm_pu"], protocol.STRATUM_QUANTILES["min_voltage_tertiles"])
    pv = conditions["true_pv_generation_mw"].to_numpy()
    positive = pv[pv > protocol.PV_ZERO_THRESHOLD_MW]
    return {
        "source": "clean power flow of the season's development days (GP-training + variance-model days)",
        "n_steps": int(len(conditions)),
        "load_tertile_bounds_mw": [float(x) for x in q_load],
        "min_voltage_tertile_bounds_pu": [float(x) for x in q_v],
        "pv_zero_threshold_mw": protocol.PV_ZERO_THRESHOLD_MW,
        "pv_high_threshold_mw": float(np.median(positive)) if positive.size else None,
        "development_reverse_flow_steps_trafo": int(conditions["reverse_flow_trafo"].sum()),
        "development_reverse_flow_steps_aggregated": int(conditions["reverse_flow_aggregated"].sum()),
        "reverse_flow_definition": protocol.REVERSE_FLOW_DEFINITION,
    }


def run(season, workers=4, log=print):
    quiet_warnings()
    t0 = time.perf_counter()
    out = paths.development_directory(season)
    (out / "selection").mkdir(parents=True, exist_ok=True)
    with isolation.development_phase():
        split = isolation.development_split(season)
        ctx = data.season_context(season, "development", {"train": split["training_days"],
                                                           "variance_model": split["variance_model_days"]}, log=log)
        layout = ctx["layout"]
        targets = layout["target_buses"]
        columns = [target_column(VOLTAGE, b) for b in targets]
        train, vmd = ctx["data"]["train"], ctx["data"]["variance_model"]
        log(f"[{season}] zero-injection buses {ctx['zi_buses']} verified on {ctx['zi_check']['n_timesteps']} "
            f"development power-flow steps")

        # ---- GP on the 25 training days (zero-injection inputs)
        X_train, Y_train = train["X_zi"], train["Y"][columns]
        start = time.perf_counter()
        model, _, fit_info = fit_gp(X_train, Y_train, VOLTAGE, paths.cache_directory(season, "development") / "checkpoints",
                                    GP_TAG)
        log(f"[{season}] {model.kernel_string()} ({time.perf_counter() - start:.0f} s)")
        scaler_check = check_scaler_on_zero_columns(model.scaler, list(X_train.columns), ctx["zi_buses"])
        pred = predict_decomposed(model, vmd["X_zi"], vmd["meta"])
        y = vmd["Y"][columns].to_numpy(float)
        e, v_lat, w0 = y - pred["mean"], pred["v_lat"], pred["w"]
        meta = vmd["meta"]
        days = meta["day"].astype(int).to_numpy()
        features = vm.operating_features(vmd["X_zi"], vmd["input_roles"])

        # ---- selection (protocol v2)
        log(f"[{season}] protocol-v2 selection on variance-model days {split['variance_model_days']}")
        result = sel.run(e, v_lat, w0, features, days, workers=workers, log=log)

        # ---- final fits on all 5 days
        fitted = {}
        for name, spec in (("B_heteroscedastic", result["B"]), ("C_constant_refit", result["C"]),
                           ("D1_cv_best", result["D1"])):
            Z = vm.feature_tensor(spec.features, features, v_lat)
            m = vm.ResidualVarianceModel(spec).fit(e, v_lat, w0, Z)
            if not m.result["success"]:
                raise RuntimeError(f"Final fit of {name} did not converge: {m.result}")
            w = m.residual_variance(w0, Z)
            if not (np.isfinite(w).all() and (w > 0).all()):
                raise RuntimeError(f"Invalid residual variance for {name}.")
            fitted[name] = (m, w)

        conditions = data.operating_conditions(ctx["payload"], ctx["payload"]["timeline"]["simbench_step"].to_numpy(),
                                               layout)
        thresholds = stratum_thresholds(conditions)

    # ---- outputs (development artifacts only)
    pd.DataFrame({"day_of_year": split["training_days"] + split["variance_model_days"],
                  "role": ["train"] * len(split["training_days"]) + ["variance_model"] * len(split["variance_model_days"])}
                 ).sort_values("day_of_year").to_csv(out / "development_days.csv", index=False)
    rows = []
    T = len(meta)
    for j, bus in enumerate(targets):
        rows.append(pd.DataFrame({
            "day_of_year": days, "step_in_day": meta["step_in_day"].astype(int).to_numpy(),
            "simbench_step": meta["simbench_step"].astype(int).to_numpy(), "timestamp": meta["timestamp"].to_numpy(),
            "bus": int(bus), "simbench_name": layout["bus_names"][bus], "measured_flag": bus in set(layout["measured_buses"]),
            "y_true": y[:, j], "mean": pred["mean"][:, j], "v_lat": v_lat[:, j], "w0": np.full(T, w0[j]),
            **{f"w_{name.split('_')[0]}": fitted[name][1][:, j] for name in fitted},
        }))
    pd.concat(rows, ignore_index=True).to_parquet(out / "variance_model_day_predictions.parquet", index=False)
    features.assign(day_of_year=days, step_in_day=meta["step_in_day"].astype(int).to_numpy(),
                    simbench_step=meta["simbench_step"].astype(int).to_numpy()).to_parquet(
        out / "variance_model_day_features.parquet", index=False)
    conditions.to_parquet(out / "development_operating_conditions.parquet", index=False)
    drop = ["per_day_nlpd", "per_day_crps"]
    result["stage_a"].drop(columns=drop).to_csv(out / "selection" / "stage_a_intercept_path.csv", index=False)
    result["paths"].drop(columns=drop).to_csv(out / "selection" / "penalty_paths.csv", index=False)
    result["classes"].drop(columns=drop).to_csv(out / "selection" / "classes.csv", index=False)
    per_day = []
    for name, table in (("stage_a", result["stage_a"]), ("class", result["classes"])):
        for _, r in table.iterrows():
            for d, v in r["per_day_nlpd"].items():
                per_day.append({"table": name, "label": r["label"], "held_out_day": int(d), "nlpd": v,
                                "crps": r["per_day_crps"][d]})
    pd.DataFrame(per_day).to_csv(out / "selection" / "cv_per_day.csv", index=False)
    write_json(out / "selection" / "summary.json", _jsonable(result["summary"]))

    hyper = model.hyperparameters()
    gp_record = {
        "kernel": model.kernel_string(), "hyperparameters": _jsonable(hyper),
        "w0_physical": _jsonable(w0), "y_train_mean": _jsonable(model.y_train_mean_),
        "y_train_std": _jsonable(model.y_train_std_), "input_columns": list(X_train.columns),
        "training_inputs_sha256": array_hash(X_train.to_numpy(float)),
        "training_targets_sha256": array_hash(Y_train.to_numpy(float)),
        "variance_model_day_mean_sha256": array_hash(pred["mean"]),
        "variance_model_day_v_lat_sha256": array_hash(v_lat),
        "decomposition_max_relative_deviation": pred["decomposition_max_relative_deviation"],
        "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
        "fit_info": _jsonable(fit_info), "scaler_check": _jsonable(scaler_check),
    }
    frozen = {
        "protocol_version": protocol.PROTOCOL_VERSION,
        "protocol_hash": protocol.protocol_hash(),
        "season": season,
        "quantity": protocol.QUANTITY,
        "training_days": split["training_days"],
        "variance_model_days": split["variance_model_days"],
        "bus_order": [int(b) for b in targets],
        "zero_injection_buses": [int(b) for b in ctx["zi_buses"]],
        "gp": gp_record,
        "models": {name: model_record(m, targets) for name, (m, _) in fitted.items()},
        "selection_summary": _jsonable(result["summary"]),
        "stratum_thresholds": thresholds,
        "variance_model_day_residual_variance_sha256": {name: array_hash(w) for name, (_, w) in fitted.items()},
    }
    write_json(out / "frozen_models.json", frozen)
    write_json(out / "zero_injection_development.json", _jsonable({"buses": ctx["zi_buses"], **ctx["zi_check"],
                                                                   "table": ctx["zi_table"].to_dict("records")}))
    write_json(out / "development_manifest.json", {
        "experiment": paths.EXPERIMENT, "phase": "development", "season": season,
        "package_version": __version__, "git": git_state(), "packages": package_versions(),
        "protocol_hash": protocol.protocol_hash(), "runtime_seconds": round(time.perf_counter() - t0, 1),
        "data_roles_read": ["train", "variance_model"],
        "test_data_read": False,
    })
    log(f"[{season}] development finished in {time.perf_counter() - t0:.0f} s -> {out}")
    return out
