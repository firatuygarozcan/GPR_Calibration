"""Clean AC power-flow ground truth, computed per season only.

PhI-GPR computes the clean SimBench ground truth once for the full 2016 year
(35 136 steps). Here the same procedure -- ``sb.get_absolute_values(...,
profiles_instead_of_study_cases=True)``, ``sb.apply_const_controllers`` and
``pandapower.timeseries.run_timeseries`` with ``init="auto"``,
``continue_on_divergence=False`` and explicit ``calculate_voltage_angles`` --
is run only on the timesteps of one season, in chronological ``simbench_step``
order. The original SimBench step identifiers and local-clock labels are kept.

Each season has its own cache folder below
``outputs/<network>/ground_truth/<schema>/<season>/``, so adding a season later
never recomputes or touches another one. Besides ``res_bus`` (p, q, |V|,
angle) the run also logs ``res_line`` for the line-loading check.

Because the full-year run initialises each step from the previous step's
solution, the first step after a gap in the step list (winter: 29 Feb -> 1 Dec)
starts from a different Newton-Raphson initial point. Both runs converge to the
same power-flow tolerance; the residual difference is measured against the
PhI-GPR exports by ``reproduction.py``.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandapower as pp
import pandas as pd
import simbench as sb
from pandapower.timeseries import run_timeseries
from pandapower.timeseries.output_writer import OutputWriter

from .config import CALCULATE_VOLTAGE_ANGLES, OUTPUT_ROOT
from .network import attach_bus_identity_columns, bus_identity_records
from .timeline import build_simbench_timeline, season_days, season_for_day, validate_simbench_timeline

GROUND_TRUTH_SCHEMA_VERSION = "simbench_timeline_v3_seasonal"
STATE_COLUMNS = ["p_mw", "q_mvar", "vm_pu", "va_degree"]
LINE_COLUMNS = ["i_from_ka", "i_to_ka", "i_ka", "loading_percent"]
ANGLE_SIGN_TOLERANCE_DEGREE = 10.0

_PAYLOAD_CACHE = {}


def safe_name(text):
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def package_version(module, package_name):
    value = getattr(module, "__version__", None)
    if value:
        return str(value)
    from importlib.metadata import version

    return str(version(package_name))


def current_versions():
    return {
        "simbench_version": package_version(sb, "simbench"),
        "pandapower_version": package_version(pp, "pandapower"),
    }


def element_counts(net):
    return {
        "bus_count": int(len(net.bus)),
        "line_count": int(len(net.line)),
        "load_count": int(len(net.load)) if "load" in net else 0,
        "sgen_count": int(len(net.sgen)) if "sgen" in net else 0,
        "gen_count": int(len(net.gen)) if "gen" in net else 0,
        "storage_count": int(len(net.storage)) if "storage" in net else 0,
    }


def ground_truth_paths(network_code, season, root=OUTPUT_ROOT):
    directory = root / safe_name(network_code) / "ground_truth" / GROUND_TRUTH_SCHEMA_VERSION / season
    return {
        "directory": directory,
        "payload": directory / "powerflow_state.pkl.gz",
        "bus_identity": directory / "bus_identity.csv",
        "validation": directory / "ground_truth_validation.json",
    }


def wrap_degrees(values):
    """Map angles to [-180, 180) degrees."""
    return (np.asarray(values, dtype=float) + 180.0) % 360.0 - 180.0


def transformer_angle_reference(net, payload):
    """Constant LV angle offset determined from the data (PhI-GPR ``dsse.transformer_angle_reference``)."""
    if len(net.trafo) != 1 or len(net.ext_grid) != 1:
        raise RuntimeError("Angle reference expects exactly one transformer and one external grid.")
    trafo = net.trafo.iloc[0]
    hv_bus, lv_bus = int(trafo["hv_bus"]), int(trafo["lv_bus"])
    ext_bus = int(net.ext_grid["bus"].iloc[0])
    ext_va = float(net.ext_grid["va_degree"].iloc[0])
    if ext_bus != hv_bus:
        raise RuntimeError("The external grid is not connected to the transformer HV bus.")
    shift = float(trafo["shift_degree"])
    va = payload["states"]["va_degree"]
    reference_deviation = float(np.max(np.abs(wrap_degrees(va[hv_bus].to_numpy(float) - ext_va))))
    if reference_deviation > 1e-9:
        raise RuntimeError("The reference-bus angle is not fixed at the ext_grid set point.")
    difference = va[lv_bus].to_numpy(float) - va[hv_bus].to_numpy(float)
    candidates = []
    for sign in (+1, -1, 0):
        residual = wrap_degrees(difference - sign * shift)
        candidates.append(
            {
                "sign": sign,
                "offset_lv_minus_hv_degree": float(sign * shift),
                "max_abs_residual_degree": float(np.max(np.abs(residual))),
                "mean_residual_degree": float(np.mean(residual)),
            }
        )
    if shift == 0.0:
        candidates = [row for row in candidates if row["sign"] == 0]
    best = min(candidates, key=lambda row: row["max_abs_residual_degree"])
    others = [row for row in candidates if row is not best]
    unambiguous = best["max_abs_residual_degree"] < ANGLE_SIGN_TOLERANCE_DEGREE and all(
        row["max_abs_residual_degree"] > 2 * ANGLE_SIGN_TOLERANCE_DEGREE for row in others
    )
    if not unambiguous:
        raise RuntimeError(f"Transformer angle offset is ambiguous: {candidates}")
    sign = int(best["sign"])
    residual = wrap_degrees(difference - sign * shift)
    theta_offset = float(wrap_degrees(ext_va + sign * shift))
    operator = {1: "+", -1: "-", 0: "+ 0 *"}[sign]
    return {
        "theta_offset_degree": theta_offset,
        "transformer_shift_degree": shift,
        "sign": sign,
        "convention": f"va_degree(lv) = va_degree(hv) {operator} shift_degree + angle drop across the transformer",
        "ext_grid_bus": ext_bus,
        "ext_grid_va_degree": ext_va,
        "trafo_hv_bus": hv_bus,
        "trafo_lv_bus": lv_bus,
        "trafo_std_type": str(trafo.get("std_type")),
        "candidates": candidates,
        "sign_unambiguous": bool(unambiguous),
        "transformer_angle_drop_degree": {
            "min": float(residual.min()),
            "mean": float(residual.mean()),
            "max": float(residual.max()),
        },
        "reference_bus_angle_max_deviation_degree": reference_deviation,
        "determined_from": "ground-truth va_degree of the transformer buses of the season's timesteps",
    }


def _normalize_logged_frame(frame, steps, columns, label):
    if frame is None or not isinstance(frame, pd.DataFrame):
        raise RuntimeError(f"OutputWriter did not return a DataFrame for {label}.")
    result = frame.copy()
    if len(result) != len(steps):
        raise RuntimeError(f"OutputWriter {label} has {len(result)} rows; expected {len(steps)}.")
    if set(steps).issubset(set(result.index)):
        result = result.reindex(steps)
    else:
        result.index = pd.Index(steps, name="simbench_step")
    lookup = {str(column): column for column in result.columns}
    missing = [column for column in columns if str(column) not in lookup]
    if missing:
        raise RuntimeError(f"OutputWriter {label} is missing columns {missing}.")
    result = result[[lookup[str(column)] for column in columns]].copy()
    result.columns = [int(column) for column in columns]
    result.index = pd.Index(steps, name="simbench_step")
    return result.astype(float)


def _bool_series(values):
    return values.map(
        lambda value: bool(value)
        if isinstance(value, (bool, np.bool_))
        else str(value).strip().lower() in {"1", "true", "yes"}
    )


def _expected_report_fields(net, network_code, season, timeline_checks, steps):
    return {
        "schema_version": GROUND_TRUTH_SCHEMA_VERSION,
        "network": str(network_code),
        "season": season,
        "calculate_voltage_angles": CALCULATE_VOLTAGE_ANGLES,
        "n_season_timesteps": int(len(steps)),
        "first_simbench_step": int(steps[0]),
        "last_simbench_step": int(steps[-1]),
        **current_versions(),
        **element_counts(net),
        **{f"timeline_{key}": value for key, value in timeline_checks.items()},
    }


def _cached_report(net, network_code, season, timeline_checks, steps):
    paths = ground_truth_paths(network_code, season)
    if not all(paths[name].exists() for name in ("payload", "bus_identity", "validation")):
        return None
    try:
        with open(paths["validation"], encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, ValueError):
        return None
    for key, value in _expected_report_fields(net, network_code, season, timeline_checks, steps).items():
        if report.get(key) != value:
            return None
    saved_identity = pd.read_csv(paths["bus_identity"])
    if saved_identity["simbench_name"].tolist() != [row["simbench_name"] for row in bus_identity_records(net)]:
        return None
    return report


def season_steps(timeline, season):
    days = set(season_days(season))
    selected = timeline[timeline["day_of_year"].astype(int).isin(days)].sort_values("simbench_step")
    return selected.reset_index(drop=True)


def build_season_ground_truth(net, network_code, season, force=False, verbose=False):
    """Run the clean AC power flow on the season's timesteps only; returns the validation report."""
    timeline = build_simbench_timeline(net)
    timeline_checks = validate_simbench_timeline(timeline)
    selected = season_steps(timeline, season)
    steps = selected["simbench_step"].astype(int).tolist()
    paths = ground_truth_paths(network_code, season)
    if not force:
        cached = _cached_report(net, network_code, season, timeline_checks, steps)
        if cached is not None:
            return cached

    paths["directory"].mkdir(parents=True, exist_ok=True)
    work_net = copy.deepcopy(net)
    bus_order = [int(bus) for bus in work_net.bus.index]
    line_order = [int(line) for line in work_net.line.index]
    absolute_values = sb.get_absolute_values(work_net, profiles_instead_of_study_cases=True)
    for key, frame in absolute_values.items():
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            if not np.array_equal(frame.index.to_numpy(dtype=int), np.arange(len(timeline))):
                raise RuntimeError(f"Absolute profile {key} is not indexed by the SimBench steps 0..N-1.")
    sb.apply_const_controllers(work_net, absolute_values)

    writer = OutputWriter(work_net, time_steps=steps, output_path=None, log_variables=[])
    for variable in STATE_COLUMNS:
        writer.log_variable("res_bus", variable, index=bus_order)
    for variable in LINE_COLUMNS:
        writer.log_variable("res_line", variable, index=line_order)

    print(f"Clean AC power flow for {season}: {len(steps)} SimBench steps "
          f"({steps[0]}..{steps[-1]}), calculate_voltage_angles={CALCULATE_VOLTAGE_ANGLES}")
    run_timeseries(
        work_net,
        time_steps=steps,
        continue_on_divergence=False,
        verbose=bool(verbose),
        init="auto",
        calculate_voltage_angles=CALCULATE_VOLTAGE_ANGLES,
    )
    parameters = writer.output.get("Parameters")
    failed, unstable = [], []
    if isinstance(parameters, pd.DataFrame) and not parameters.empty:
        if "powerflow_failed" in parameters.columns:
            failed = parameters.loc[_bool_series(parameters["powerflow_failed"])].index.astype(int).tolist()
        if "controller_unstable" in parameters.columns:
            unstable = parameters.loc[_bool_series(parameters["controller_unstable"])].index.astype(int).tolist()
    if failed or unstable:
        raise RuntimeError(f"Power-flow failures {failed[:10]} / controller instability {unstable[:10]}.")
    effective = work_net._options.get("calculate_voltage_angles")
    if effective != CALCULATE_VOLTAGE_ANGLES:
        raise RuntimeError(f"pandapower used calculate_voltage_angles={effective!r}.")

    states = {
        variable: _normalize_logged_frame(writer.output.get(f"res_bus.{variable}"), steps, bus_order, f"res_bus.{variable}")
        for variable in STATE_COLUMNS
    }
    lines = {
        variable: _normalize_logged_frame(writer.output.get(f"res_line.{variable}"), steps, line_order, f"res_line.{variable}")
        for variable in LINE_COLUMNS
    }
    for name, frame in {**states, **lines}.items():
        if not np.isfinite(frame.to_numpy(float)).all():
            raise RuntimeError(f"Ground truth {name} contains NaN/inf.")

    payload = {
        "schema_version": GROUND_TRUTH_SCHEMA_VERSION,
        "network": str(network_code),
        "season": season,
        "timeline": selected.copy(),
        "bus_order": bus_order,
        "line_order": line_order,
        "states": states,
        "lines": lines,
    }
    angle_reference = transformer_angle_reference(work_net, payload)
    pd.to_pickle(payload, paths["payload"], compression="gzip")
    pd.DataFrame(bus_identity_records(work_net)).to_csv(paths["bus_identity"], index=False)
    gaps = np.flatnonzero(np.diff(np.asarray(steps)) != 1)
    report = {
        **_expected_report_fields(net, network_code, season, timeline_checks, steps),
        "n_season_days": int(selected["day_of_year"].nunique()),
        "step_blocks": [
            [int(block[0]), int(block[-1])]
            for block in np.split(np.asarray(steps), gaps + 1)
        ],
        "profile_binding": "simbench.get_absolute_values(profiles_instead_of_study_cases=True) + apply_const_controllers",
        "powerflow_engine": "pandapower.timeseries.run_timeseries / runpp",
        "powerflow_init": "auto",
        "continue_on_divergence": False,
        "calculate_voltage_angles_effective": effective,
        "failed_powerflow_timesteps": 0,
        "controller_unstable_timesteps": 0,
        "ground_truth_contains_noise": False,
        "ground_truth_contains_sensor_masking": False,
        "logged": {"res_bus": STATE_COLUMNS, "res_line": LINE_COLUMNS},
        "angle_reference": angle_reference,
    }
    with open(paths["validation"], "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _PAYLOAD_CACHE.pop(str(paths["payload"]), None)
    return report


def load_season_payload(net, network_code, season):
    """Validated season payload (built on first use)."""
    build_season_ground_truth(net, network_code, season)
    path = ground_truth_paths(network_code, season)["payload"]
    key = str(path)
    if key not in _PAYLOAD_CACHE:
        payload = pd.read_pickle(path, compression="gzip")
        if payload.get("schema_version") != GROUND_TRUTH_SCHEMA_VERSION or payload.get("season") != season:
            raise RuntimeError(f"Cached ground truth {path} has the wrong schema or season.")
        _PAYLOAD_CACHE[key] = payload
    return _PAYLOAD_CACHE[key]


def season_report(network_code, season):
    with open(ground_truth_paths(network_code, season)["validation"], encoding="utf-8") as file:
        return json.load(file)


def _long_ground_truth_from_payload(payload, days):
    """Long ground-truth frame (one row per step and bus), as PhI-GPR ``_long_ground_truth_from_payload``."""
    timeline = payload["timeline"]
    days = sorted(set(int(day) for day in days))
    invalid = [day for day in days if day not in set(timeline["day_of_year"].astype(int))]
    if invalid:
        raise ValueError(f"Day(s) {invalid} are not in the {payload['season']} ground truth.")
    selected = timeline[timeline["day_of_year"].astype(int).isin(days)].sort_values("simbench_step")
    steps = selected["simbench_step"].astype(int).tolist()
    buses = [int(bus) for bus in payload["bus_order"]]
    result = selected.loc[selected.index.repeat(len(buses))].reset_index(drop=True)
    result["time_step"] = result["simbench_step"].astype(int)
    result["profile_index"] = result["simbench_step"].astype(str)
    result["day"] = result["day_of_year"].astype(int)
    result["time"] = result["timestamp"].astype(str).str[-5:]
    result["bus"] = np.tile(np.asarray(buses, dtype=int), len(steps))
    for variable in STATE_COLUMNS:
        result[variable] = payload["states"][variable].loc[steps, buses].to_numpy(dtype=float).reshape(-1)
    return result


def load_ground_truth(net, network_code, days):
    """Clean ground truth of the given days (all days must lie in seasonal caches)."""
    days = sorted(set(int(day) for day in days))
    if not days:
        raise ValueError("At least one day is required.")
    frames = []
    for season in sorted({season_for_day(day) for day in days}):
        payload = load_season_payload(net, network_code, season)
        frames.append(_long_ground_truth_from_payload(payload, [d for d in days if season_for_day(d) == season]))
    truth = pd.concat(frames, ignore_index=True)
    truth = attach_bus_identity_columns(truth, bus_identity_records(net), bus_column="bus")
    return truth.sort_values(["simbench_step", "bus"]).reset_index(drop=True)
