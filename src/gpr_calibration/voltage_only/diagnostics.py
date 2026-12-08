"""Training-only preprocessing diagnostics (computed before the protocol was written and before any fit).

Inputs of Model A (35 physical P, Q, |V| measurements; its 8 known-zero columns are 0 after scaling and add no
distance) and of Models B-E (the 13 noisy |V| measurements); targets (clean |V| of the 43 non-reference buses).
Nothing here uses a calibration or test day.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..provenance import git_state, package_versions, write_json
from .preprocessing import common_scale, distance_table, feature_diagnostics, noise_share_summary, output_scale


def run(ctx, out, log=print):
    t0 = time.perf_counter()
    target = out / "preprocessing"
    target.mkdir(parents=True, exist_ok=True)
    train = ctx["sets"]["training"]
    X, X_clean, Y = train["X"], train["X_clean"], train["Y"]
    layout = ctx["layout"]
    v_cols = ctx["voltage_columns"]
    physical = [c for c in X.columns if not c.startswith("zi_bus_")]
    if not set(physical) <= set(X_clean.columns):
        raise RuntimeError("A physical input column has no clean counterpart.")

    v_frame = feature_diagnostics(X, X_clean, v_cols)
    a_frame = feature_diagnostics(X, X_clean, physical)
    v_frame.to_csv(target / "voltage_feature_diagnostics.csv", index=False)
    a_frame.to_csv(target / "model_a_feature_diagnostics.csv", index=False)
    shares = pd.DataFrame([noise_share_summary(v_frame, "V only (13 |V|)"),
                           noise_share_summary(a_frame, "P, Q, V (35 physical)"),
                           *[noise_share_summary(a_frame[a_frame["quantity"] == q], f"{q} of model A")
                             for q in ("p_mw", "q_mvar", "vm_pu")]])
    shares.to_csv(target / "noise_share_summary.csv", index=False)

    spaces = {"V standardized (B, D)": (v_cols, "standardized"),
              "V raw p.u. (C, E)": (v_cols, "raw_pu"),
              "V raw, internal units (C, E)": (v_cols, "raw_internal"),
              "P, Q, V standardized (A)": (physical, "standardized")}
    distances = distance_table(X, X_clean, spaces)
    distances.to_csv(target / "pairwise_distances.csv", index=False)

    y = Y.to_numpy(float)
    s_y = output_scale(y)
    s_x = v_frame["sd_noisy"].to_numpy()
    measured = set(int(b) for b in layout["measured_buses"])
    targets = pd.DataFrame({"bus": [int(b) for b in layout["target_buses"]],
                            "measured_flag": [int(b) in measured for b in layout["target_buses"]],
                            "y_mean_pu": y.mean(axis=0), "y_sd_pu": s_y})
    S_y = common_scale(s_y ** 2)
    targets["sd_over_common_scale"] = s_y / S_y
    targets["prior_amplitude_ratio_standardized_over_centred"] = (s_y / S_y) ** 2
    targets.to_csv(target / "target_scales.csv", index=False)

    S_x = common_scale(s_x ** 2)
    scales = {
        "n_training_rows": int(len(X)), "training_days": ctx["split"]["gp1_days"],
        "voltage_input_columns": v_cols, "n_voltage_inputs": len(v_cols),
        "S_x_pu": S_x, "S_x_definition": "sqrt(mean_d s_d^2), s_d = population SD of noisy |V| input d (training rows)",
        "s_x_min_pu": float(s_x.min()), "s_x_max_pu": float(s_x.max()), "s_x_max_over_min": float(s_x.max() / s_x.min()),
        "S_y_pu": S_y, "S_y_definition": "sqrt(mean_i s_i^2), s_i = population SD of clean |V| target i (training rows)",
        "s_y_min_pu": float(s_y.min()), "s_y_max_pu": float(s_y.max()), "s_y_max_over_min": float(s_y.max() / s_y.min()),
        "raw_input_start_and_bounds_pu": {"length_scale_start": S_x, "length_scale_bounds": [1e-2 * S_x, 1e3 * S_x]},
        "centred_output_start_and_bounds_pu2": {
            "constant_value_start": S_y ** 2, "constant_value_bounds": [1e-3 * S_y ** 2, 1e3 * S_y ** 2],
            "noise_level_start": 1e-3 * S_y ** 2, "noise_level_bounds": [1e-8 * S_y ** 2, S_y ** 2],
            "alpha": 1e-10 * S_y ** 2},
        "rms_pairwise_distance_ratio_raw_over_standardized_expected": S_x,
        "seconds": time.perf_counter() - t0, "git": git_state(), "package_versions": package_versions(),
    }
    write_json(target / "scales.json", scales)
    v = shares.iloc[0]
    log(f"|V| inputs: SNR {v['snr_min']:.2f}-{v['snr_max']:.2f}; noise share of E d^2 raw {v['noise_share_raw']:.3f}, "
        f"standardized {v['noise_share_standardized']:.3f}; S_x = {S_x:.3e} p.u., S_y = {S_y:.3e} p.u.")
    return scales
