"""Role-restricted ground truth and |V| datasets.

The clean AC power flow is run with the procedure of ``ground_truth.py``
(SimBench absolute profiles, constant controllers, ``run_timeseries`` with
``init="auto"``) but only on the timesteps of the requested *role*:

* ``development``: the GP-training and variance-model days of the season;
* ``test``: the test days, only after the freeze has been verified.

Each role has its own cache (``outputs/.../heteroscedastic_seasonal/<season>/<role>/``),
so the development phase neither computes nor reads test-day power flows.
Besides the bus states, the transformer (``res_trafo``) and the external grid
(``res_ext_grid``) are logged for the reverse-power-flow definition.

Because ``init="auto"`` starts each step from the previous solution, a run on a
subset of steps can differ from a full-season run at the level of the
power-flow tolerance (~1e-12 p.u.).
"""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import simbench as sb
from pandapower.timeseries import run_timeseries
from pandapower.timeseries.output_writer import OutputWriter

from ...config import CALCULATE_VOLTAGE_ANGLES, NETWORK, TEST_NOISE_SEED, TRAIN_NOISE_SEED
from ...dataset import add_noise_by_day, build_voltage_dataset
from ...ground_truth import (
    STATE_COLUMNS,
    _bool_series,
    _long_ground_truth_from_payload,
    _normalize_logged_frame,
    current_versions,
)
from ...network import attach_bus_identity_columns, bus_identity_records, experiment_layout, load_network
from ...physics import YbusModel
from ...timeline import build_simbench_timeline, validate_simbench_timeline
from ..zero_injection import (
    apply_zero_injection_inputs,
    check_zero_injection_inputs,
    identify_zero_injection_buses,
    verify_against_powerflow,
)
from . import isolation, paths

SCHEMA = "seasonal_heteroscedastic_ground_truth_v1"
TRAFO_COLUMNS = ("p_hv_mw", "q_hv_mvar", "p_lv_mw", "q_lv_mvar", "loading_percent")
EXT_GRID_COLUMNS = ("p_mw", "q_mvar")
NOISE_SEEDS = {"train": TRAIN_NOISE_SEED, "variance_model": TRAIN_NOISE_SEED, "test": TEST_NOISE_SEED}


def _hash_frame(frame):
    return hashlib.sha256(np.ascontiguousarray(frame.to_numpy(float)).tobytes()).hexdigest()


def run_powerflow(net, season, days, role, force=False, log=print):
    """Clean power flow of the given days of ``role``; cached per season and role."""
    days = isolation.check_request(season, days, role)
    timeline = build_simbench_timeline(net)
    validate_simbench_timeline(timeline)
    selected = timeline[timeline["day_of_year"].astype(int).isin(days)].sort_values("simbench_step").reset_index(drop=True)
    steps = selected["simbench_step"].astype(int).tolist()
    directory = paths.cache_directory(season, role)
    path = directory / "powerflow.pkl.gz"
    meta_path = directory / "powerflow.json"
    expected = {"schema": SCHEMA, "network": NETWORK, "season": season, "role": role, "days": days,
                "n_steps": len(steps), **current_versions()}
    if not force and path.exists() and meta_path.exists():
        with open(meta_path, encoding="utf-8") as file:
            if json.load(file).get("expected") == expected:
                return pd.read_pickle(path, compression="gzip")
    directory.mkdir(parents=True, exist_ok=True)
    work = copy.deepcopy(net)
    bus_order = [int(b) for b in work.bus.index]
    absolute = sb.get_absolute_values(work, profiles_instead_of_study_cases=True)
    sb.apply_const_controllers(work, absolute)
    writer = OutputWriter(work, time_steps=steps, output_path=None, log_variables=[])
    for variable in STATE_COLUMNS:
        writer.log_variable("res_bus", variable, index=bus_order)
    trafo_order = [int(t) for t in work.trafo.index]
    ext_order = [int(g) for g in work.ext_grid.index]
    for variable in TRAFO_COLUMNS:
        writer.log_variable("res_trafo", variable, index=trafo_order)
    for variable in EXT_GRID_COLUMNS:
        writer.log_variable("res_ext_grid", variable, index=ext_order)
    log(f"[{season}/{role}] clean AC power flow on {len(steps)} steps of {len(days)} days")
    run_timeseries(work, time_steps=steps, continue_on_divergence=False, verbose=False, init="auto",
                   calculate_voltage_angles=CALCULATE_VOLTAGE_ANGLES)
    parameters = writer.output.get("Parameters")
    if isinstance(parameters, pd.DataFrame) and not parameters.empty and "powerflow_failed" in parameters.columns:
        failed = parameters.loc[_bool_series(parameters["powerflow_failed"])].index.tolist()
        if failed:
            raise RuntimeError(f"Power flow failed at steps {failed[:10]}")
    states = {v: _normalize_logged_frame(writer.output.get(f"res_bus.{v}"), steps, bus_order, f"res_bus.{v}")
              for v in STATE_COLUMNS}
    trafo = {v: _normalize_logged_frame(writer.output.get(f"res_trafo.{v}"), steps, trafo_order, f"res_trafo.{v}")
             for v in TRAFO_COLUMNS}
    ext_grid = {v: _normalize_logged_frame(writer.output.get(f"res_ext_grid.{v}"), steps, ext_order,
                                           f"res_ext_grid.{v}") for v in EXT_GRID_COLUMNS}
    for name, frame in {**states, **trafo, **ext_grid}.items():
        if not np.isfinite(frame.to_numpy(float)).all():
            raise RuntimeError(f"Non-finite power-flow result {name}")
    absolute_steps = {
        "true_total_load_mw": absolute[("load", "p_mw")].loc[steps].sum(axis=1).to_numpy(),
        "true_pv_generation_mw": absolute[("sgen", "p_mw")].loc[steps].sum(axis=1).to_numpy(),
        "true_storage_power_mw": absolute[("storage", "p_mw")].loc[steps].sum(axis=1).to_numpy()
        if ("storage", "p_mw") in absolute else np.zeros(len(steps)),
    }
    payload = {"schema_version": SCHEMA, "season": season, "role": role, "days": days, "timeline": selected,
               "bus_order": bus_order, "states": states, "trafo": trafo, "ext_grid": ext_grid,
               "profiles": pd.DataFrame(absolute_steps, index=pd.Index(steps, name="simbench_step"))}
    pd.to_pickle(payload, path, compression="gzip")
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump({"expected": expected, "vm_pu_sha256": _hash_frame(states["vm_pu"])}, file, indent=2)
    return payload


def role_dataset(net, layout, payload, days, noise_seed, zi_buses):
    """Noisy inputs (original and ZI-treated), |V| targets and metadata of whole days."""
    long = _long_ground_truth_from_payload(payload, days)
    long = attach_bus_identity_columns(long, bus_identity_records(net), bus_column="bus")
    long = long.sort_values(["simbench_step", "bus"]).reset_index(drop=True)
    X_clean, Y, meta, targets, unmeasured = build_voltage_dataset(
        long, layout["measured_buses"], layout["all_buses"], layout["reference_buses"])
    if targets != layout["target_buses"] or unmeasured != layout["unmeasured_buses"]:
        raise RuntimeError("Bus ordering differs from the experiment layout.")
    X = add_noise_by_day(X_clean, meta, noise_seed)
    X_zi, roles = apply_zero_injection_inputs(X, X_clean, zi_buses, layout["measured_buses"])
    check_zero_injection_inputs(X_zi, zi_buses)
    return {"X_original": X, "X_zi": X_zi, "X_clean": X_clean, "Y": Y, "meta": meta, "input_roles": roles}


def operating_conditions(payload, steps, layout):
    """Per-step clean operating conditions (retrospective grouping only; never a model input)."""
    steps = np.asarray(steps, int)
    targets = [int(b) for b in layout["target_buses"]]
    p = payload["states"]["p_mw"].loc[steps, targets].to_numpy()
    vm = payload["states"]["vm_pu"].loc[steps, targets].to_numpy()
    trafo_p = payload["trafo"]["p_hv_mw"].loc[steps].to_numpy().sum(axis=1)
    profiles = payload["profiles"].loc[steps]
    return pd.DataFrame({
        "simbench_step": steps,
        "true_total_load_mw": profiles["true_total_load_mw"].to_numpy(),
        "true_pv_generation_mw": profiles["true_pv_generation_mw"].to_numpy(),
        "true_storage_power_mw": profiles["true_storage_power_mw"].to_numpy(),
        "true_trafo_p_hv_mw": trafo_p,
        "true_ext_grid_p_mw": payload["ext_grid"]["p_mw"].loc[steps].to_numpy().sum(axis=1),
        "true_net_lv_demand_mw": p.sum(axis=1),
        "reverse_flow_trafo": trafo_p < 0,
        "reverse_flow_aggregated": p.sum(axis=1) < 0,
        "true_min_vm_pu": vm.min(axis=1),
        "true_mean_vm_pu": vm.mean(axis=1),
        "true_max_vm_pu": vm.max(axis=1),
    })


def season_context(season, role, days_by_name, log=print, powerflow=run_powerflow):
    """Network, layout, ZI buses, power flow and datasets for the named day lists of one role.

    ``powerflow`` is injectable so that the isolation tests can record requests
    without running a power flow.
    """
    net = load_network(NETWORK)
    layout = experiment_layout(net)
    all_days = sorted(set(d for days in days_by_name.values() for d in days))
    isolation.check_request(season, all_days, role)
    payload = powerflow(net, season, all_days, role, log=log)
    zi_buses, zi_table = identify_zero_injection_buses(net, layout["reference_buses"])
    zi_check = verify_against_powerflow(payload, zi_buses, YbusModel(net))
    if not zi_check["passed"]:
        raise RuntimeError(f"Zero-injection verification failed on the {role} steps: {zi_check}")
    data = {name: role_dataset(net, layout, payload, days, NOISE_SEEDS[name], zi_buses)
            for name, days in days_by_name.items()}
    return {"net": net, "layout": layout, "payload": payload, "zi_buses": zi_buses, "zi_table": zi_table,
            "zi_check": zi_check, "data": data}
