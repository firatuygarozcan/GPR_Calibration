"""Split, zero-injection treated inputs and data-separation checks.

The test matrix is built only by :func:`test_data`, which the pipeline calls in
the test stage after the frozen record exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import NETWORK, TEST_NOISE_SEED, TRAIN_NOISE_SEED
from ..dataset import state_matrices, target_column
from ..timeline import block_centre_days, seasonal_train_test_split
from .config import EXPECTED_ZERO_INJECTION_BUSES, N_RESIDUAL_DAYS, QUANTITY
from .zero_injection import (
    apply_zero_injection_inputs,
    check_zero_injection_inputs,
    identify_zero_injection_buses,
    verify_against_powerflow,
)


def two_stage_split(season, n_available_days=366, n_residual_days=N_RESIDUAL_DAYS):
    """Original 30/61 split; the 30 training days -> 15 GP1 days + 15 residual days (block centres)."""
    original = seasonal_train_test_split(n_available_days)[season]
    ordered = [int(d) for d in original["training_days"]]  # season order (Jan..Feb, Dec)
    residual = block_centre_days(ordered, n_residual_days)
    residual_set = set(residual)
    gp1 = [d for d in ordered if d not in residual_set]
    test = [int(d) for d in original["test_days"]]
    if set(gp1) & residual_set or set(gp1) & set(test) or residual_set & set(test):
        raise RuntimeError("GP1, residual and test days overlap.")
    if sorted(gp1 + residual) != sorted(ordered) or len(gp1) != len(ordered) - n_residual_days:
        raise RuntimeError("GP1 and residual days do not partition the original training days.")
    if sorted(gp1 + residual + test) != sorted(original["all_days"]):
        raise RuntimeError("The split does not cover the season exactly once.")
    return {
        "season": season,
        "all_days": [int(d) for d in original["all_days"]],
        "original_training_days": ordered,
        "gp1_days": gp1,
        "residual_days": residual,
        "test_days": test,
        "rule": f"block centre: {len(ordered)} chronologically ordered training days in {n_residual_days} blocks "
                f"of {len(ordered) // n_residual_days}; the lower-middle (first) day of each block is a residual day, "
                "the other day a GP1 day",
    }


def zero_injection_setup(net, layout, payload, ybus):
    zi_buses, table = identify_zero_injection_buses(net, layout["reference_buses"])
    check = verify_against_powerflow(payload, zi_buses, ybus)
    if not check["passed"]:
        raise RuntimeError(f"Zero-injection verification against the power flow failed: {check}")
    if tuple(zi_buses) != EXPECTED_ZERO_INJECTION_BUSES:
        raise RuntimeError(f"Zero-injection buses {zi_buses} differ from {EXPECTED_ZERO_INJECTION_BUSES}.")
    return zi_buses, table, check


def build_set(net, layout, theta_offset, days, seed, zi_buses):
    """Noisy original inputs -> ZI-treated inputs, clean |V| targets and metadata for whole days."""
    d = state_matrices(net, NETWORK, layout, days, seed, theta_offset)
    X_zi, roles = apply_zero_injection_inputs(d["X"], d["X_clean"], zi_buses, layout["measured_buses"])
    check_zero_injection_inputs(X_zi, zi_buses)
    columns = [target_column(QUANTITY, b) for b in layout["target_buses"]]
    return {"X": X_zi, "X_original": d["X"], "X_clean": d["X_clean"], "Y": d["Y"][QUANTITY][columns],
            "meta": d["meta"], "roles": roles, "days": [int(x) for x in days], "seed": int(seed)}


def development_data(net, layout, theta_offset, split, zi_buses):
    """GP1 days, residual days and all 30 development days (Model A); no test day."""
    sets = {
        "gp1": build_set(net, layout, theta_offset, split["gp1_days"], TRAIN_NOISE_SEED, zi_buses),
        "residual": build_set(net, layout, theta_offset, split["residual_days"], TRAIN_NOISE_SEED, zi_buses),
        "development30": build_set(net, layout, theta_offset, split["original_training_days"], TRAIN_NOISE_SEED,
                                   zi_buses),
    }
    return sets


def test_data(net, layout, theta_offset, split, zi_buses):
    return build_set(net, layout, theta_offset, split["test_days"], TEST_NOISE_SEED, zi_buses)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def days_of(dataset):
    return set(dataset["meta"]["day"].astype(int).unique().tolist())


def check_rows_belong(dataset, allowed_days, name):
    present = days_of(dataset)
    if not present <= set(int(d) for d in allowed_days) or present != set(int(d) for d in dataset["days"]):
        raise RuntimeError(f"{name}: rows of days {sorted(present - set(allowed_days))} do not belong here.")
    return sorted(present)


def check_noise_realizations(subset, full, name):
    """Rows of a subset built on its own equal the same rows of the 30-day build (same seed per day)."""
    rows = full["meta"]["day"].astype(int).isin(subset["days"]).to_numpy()
    for key in ("X", "X_original", "X_clean", "Y"):
        left = subset[key].to_numpy(float)
        right = full[key].to_numpy(float)[rows]
        if list(subset[key].columns) != list(full[key].columns) or not np.array_equal(left, right):
            raise RuntimeError(f"{name}: {key} differs from the corresponding rows of the 30-day build.")
    if not np.array_equal(subset["meta"]["simbench_step"].to_numpy(), full["meta"]["simbench_step"].to_numpy()[rows]):
        raise RuntimeError(f"{name}: timestep order differs from the 30-day build.")
    return True


def zero_injection_input_report(dataset, zi_buses, measured_buses, name):
    """Known-zero columns exactly 0; every physical measurement equal to its original noisy value."""
    X, X_orig, X_clean = dataset["X"], dataset["X_original"], dataset["X_clean"]
    rows = []
    for bus in zi_buses:
        for quantity in ("p_mw", "q_mvar"):
            column = f"zi_bus_{bus}_{quantity}"
            values = X[column].to_numpy(float)
            rows.append({"dataset": name, "column": column, "bus": int(bus), "quantity": quantity,
                         "measured_bus": int(bus) in set(measured_buses), "n_rows": int(len(values)),
                         "n_exact_zero": int((values == 0.0).sum()), "max_abs": float(np.abs(values).max())})
            if not (values == 0.0).all():
                raise RuntimeError(f"{name}: {column} is not exactly zero.")
    physical = [c for c in X.columns if not c.startswith("zi_bus_")]
    if not np.array_equal(X[physical].to_numpy(float), X_orig[physical].to_numpy(float)):
        raise RuntimeError(f"{name}: a physical measurement changed under the ZI treatment.")
    vm_columns = [c for c in physical if c.endswith("_vm_pu")]
    noisy_vm = bool((X[vm_columns].to_numpy(float) != X_clean[vm_columns].to_numpy(float)).mean() > 0.99)
    if not noisy_vm:
        raise RuntimeError(f"{name}: measured |V| inputs are not noisy.")
    removed = [c for c in X_orig.columns if c not in X.columns]
    expected_removed = [f"bus_{b}_{q}" for b in zi_buses if b in set(measured_buses) for q in ("p_mw", "q_mvar")]
    if sorted(removed) != sorted(expected_removed):
        raise RuntimeError(f"{name}: removed columns {removed} differ from {expected_removed}.")
    return pd.DataFrame(rows), {"physical_columns_unchanged": True, "vm_columns_noisy": noisy_vm,
                                "n_vm_columns": len(vm_columns), "removed_noise_only_columns": removed}
