"""Inputs, targets and measurement noise (PhI-GPR ``seasonal/dsse.py``, unchanged).

Inputs are the noisy P, Q and |V| of the fixed measured buses; targets are the
clean |V| and theta_rel = va_degree - theta_offset at all non-reference buses.
Noise is drawn per day from ``SeedSequence([base_seed, day])``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    ANGLE_REL_MAX_ABS_DEGREE,
    ANGLE_STD_DEGREE,
    MEASUREMENTS,
    P_RELATIVE_STD,
    Q_RELATIVE_STD,
    USE_MEASUREMENT_NOISE,
    V_RELATIVE_STD,
)
from .ground_truth import STATE_COLUMNS, load_ground_truth, wrap_degrees
from .timeline import day_noise_seed

VOLTAGE = "vm_pu"
ANGLE = "va_rel_degree"
UNITS = {VOLTAGE: "p.u.", ANGLE: "degree"}


def target_column(quantity, bus):
    return f"bus_{int(bus)}_{quantity}"


def build_voltage_dataset(ground_truth, measured_buses, all_buses, reference_buses, measurements=MEASUREMENTS):
    measured_buses = [int(bus) for bus in measured_buses]
    all_buses = [int(bus) for bus in all_buses]
    references = set(int(bus) for bus in reference_buses)
    pivots = {
        state: ground_truth.pivot(index="time_step", columns="bus", values=state).reindex(columns=all_buses)
        for state in STATE_COLUMNS
    }
    X = pd.DataFrame(
        {f"bus_{bus}_{state}": pivots[state][bus] for bus in measured_buses for state in measurements}
    )
    if X.isna().any().any():
        raise RuntimeError("NaN values found in the measurement matrix.")
    target_buses = [bus for bus in all_buses if bus not in references]
    measured_set = set(measured_buses)
    evaluation_buses = [bus for bus in target_buses if bus not in measured_set]
    y_voltage = pd.DataFrame({f"bus_{bus}_vm_pu": pivots["vm_pu"][bus] for bus in target_buses})
    metadata_columns = [
        column
        for column in ["time_step", "simbench_step", "timestamp", "date", "day_of_year", "step_in_day",
                       "profile_index", "day", "time"]
        if column in ground_truth.columns
    ]
    metadata = ground_truth[metadata_columns].drop_duplicates("time_step").set_index("time_step").reindex(X.index)
    return X, y_voltage, metadata, target_buses, evaluation_buses


def build_state_dataset(ground_truth, measured_buses, all_buses, reference_buses, theta_offset_degree,
                        measurements=MEASUREMENTS, max_abs_theta_rel_degree=ANGLE_REL_MAX_ABS_DEGREE):
    X, y_voltage, metadata, target_buses, evaluation_buses = build_voltage_dataset(
        ground_truth, measured_buses, all_buses, reference_buses, measurements=measurements
    )
    if any(column.endswith("_va_degree") for column in X.columns):
        raise RuntimeError("Angle measurements must not be part of the inputs.")
    references = set(int(bus) for bus in reference_buses)
    if references & set(target_buses):
        raise RuntimeError("A reference bus must never be a prediction target.")
    angles = (
        ground_truth.pivot(index="time_step", columns="bus", values="va_degree")
        .reindex(columns=[int(bus) for bus in all_buses])
        .reindex(X.index)
    )
    values = angles[target_buses].to_numpy(float)
    if not np.isfinite(values).all():
        raise RuntimeError("Ground-truth va_degree contains NaN/inf for a target bus.")
    relative = wrap_degrees(values - float(theta_offset_degree))
    if float(np.max(np.abs(relative))) >= float(max_abs_theta_rel_degree):
        raise RuntimeError("|theta_rel| exceeds its threshold; the angle offset is wrong.")
    y_angle = pd.DataFrame(relative, index=X.index, columns=[f"bus_{bus}_va_rel_degree" for bus in target_buses])
    if [int(c.split("_")[1]) for c in y_voltage.columns] != [int(c.split("_")[1]) for c in y_angle.columns]:
        raise RuntimeError("Voltage and angle targets do not share one bus order.")
    return X, y_voltage, y_angle, metadata, target_buses, evaluation_buses


def add_measurement_noise(X, seed):
    noisy = X.copy()
    rng = np.random.default_rng(seed)
    for column in noisy.columns:
        values = noisy[column].to_numpy(float)
        if column.endswith("_p_mw"):
            std = np.maximum(np.abs(values) * P_RELATIVE_STD, 1e-6) if P_RELATIVE_STD > 0 else np.zeros_like(values)
        elif column.endswith("_q_mvar"):
            std = np.maximum(np.abs(values) * Q_RELATIVE_STD, 1e-6) if Q_RELATIVE_STD > 0 else np.zeros_like(values)
        elif column.endswith("_vm_pu"):
            std = np.abs(values) * V_RELATIVE_STD
        elif column.endswith("_va_degree"):
            std = np.full(values.shape, ANGLE_STD_DEGREE, dtype=float)
        else:
            continue
        noisy[column] = values + rng.normal(0.0, std)
    return noisy


def add_noise_by_day(X_clean, metadata, base_seed):
    """Measurement noise with deterministic, day-specific seeds."""
    if not USE_MEASUREMENT_NOISE:
        return X_clean.copy()
    noisy = X_clean.copy()
    meta = metadata.loc[X_clean.index]
    for day in sorted(meta["day"].astype(int).unique()):
        mask = meta["day"].astype(int).eq(int(day))
        X_day_noisy = add_measurement_noise(X_clean.loc[mask].copy(), day_noise_seed(base_seed, day))
        noisy.loc[X_day_noisy.index, X_day_noisy.columns] = X_day_noisy
    return noisy


def state_matrices(net, network_code, layout, days, noise_seed, theta_offset_degree):
    """Noisy inputs, both targets and metadata for whole days (pipeline-identical to PhI-GPR)."""
    truth = load_ground_truth(net, network_code, days)
    X_clean, y_v, y_a, meta, targets, unmeasured = build_state_dataset(
        truth, layout["measured_buses"], layout["all_buses"], layout["reference_buses"], theta_offset_degree
    )
    if targets != layout["target_buses"] or unmeasured != layout["unmeasured_buses"]:
        raise RuntimeError("Bus ordering differs from the experiment layout.")
    X = add_noise_by_day(X_clean, meta, noise_seed)
    return {"X": X, "X_clean": X_clean, "Y": {VOLTAGE: y_v, ANGLE: y_a}, "meta": meta}
