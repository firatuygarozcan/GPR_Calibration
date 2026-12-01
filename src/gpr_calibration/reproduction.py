"""Reproduction check against the exported PhI-GPR per-bus-noise results (read only).

The per-output-noise GP is refitted here on the *original* 30 training days of
the season, exactly as in PhI-GPR, and its test predictions, hyperparameters
and metrics are compared with ``results/phi_v_busnoise`` and
``results/phi_theta_busnoise`` of the PhI-GPR reference commit. The PhI-GPR
files are only read. The check also verifies that the calibration days carry
the same noisy inputs as in the original training matrix.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TARGETS, TRAIN_NOISE_SEED
from .dataset import VOLTAGE, state_matrices, target_column
from .evaluation import scope_positions
from .ground_truth import safe_name
from .config import NETWORK, OUTPUT_ROOT
from .provenance import file_sha256, write_json
from .scoring import marginal_metrics

VARIANTS = {"vm_pu": "phi_v_busnoise", "va_rel_degree": "phi_theta_busnoise"}


def reproduce_original(season, net, layout, theta_offset, data, reference_results, out_dir, log=print):
    from .pipeline import fit_gp, predict_batched  # local import avoids a cycle

    out_dir.mkdir(parents=True, exist_ok=True)
    reference_results = Path(reference_results)
    manifests = {}
    for quantity, variant in VARIANTS.items():
        with open(reference_results / variant / "manifest.json", encoding="utf-8") as file:
            manifests[quantity] = json.load(file)
    original_train = [int(d) for d in manifests[VOLTAGE]["train_days_by_season"][season]]
    original_test = [int(d) for d in manifests[VOLTAGE]["test_days_by_season"][season]]
    split_days = sorted(data["train"]["meta"]["day"].astype(int).unique().tolist()
                        + data["calibration"]["meta"]["day"].astype(int).unique().tolist())
    checks = {
        "original_training_days_equal": sorted(original_train) == split_days,
        "original_test_days_equal": original_test == sorted(data["test"]["meta"]["day"].astype(int).unique().tolist()),
        "bus_order_equal": [int(r["bus"]) for r in manifests[VOLTAGE]["bus_order"]] == layout["target_buses"],
        "measured_buses_equal": sorted(int(b) for b in manifests[VOLTAGE]["measured_buses"]) == layout["measured_buses"],
        "theta_offset_equal": float(manifests[VOLTAGE]["angle_reference"]["theta_offset_degree"]) == theta_offset,
    }

    original = state_matrices(net, NETWORK, layout, original_train, TRAIN_NOISE_SEED, theta_offset)
    if list(original["X"].columns) != [c for c in manifests[VOLTAGE]["input_columns"]]:
        checks["input_columns_equal"] = False
    else:
        checks["input_columns_equal"] = True
    for name in ("train", "calibration"):
        X = data[name]["X"]
        checks[f"{name}_inputs_identical_to_original_training_rows"] = bool(
            np.array_equal(original["X"].loc[X.index].to_numpy(), X.to_numpy()))
    if not all(checks.values()):
        raise RuntimeError(f"Reproduction pre-checks failed: {checks}")

    columns = {q: [target_column(q, b) for b in layout["target_buses"]] for q in TARGETS}
    comparison, metric_rows, hyper_rows = {"checks": checks}, [], []
    positions = scope_positions(layout)
    for quantity in TARGETS:
        model, _, seconds = fit_gp(original["X"], original["Y"][quantity][columns[quantity]], quantity,
                                   OUTPUT_ROOT / safe_name(NETWORK) / "models" / season, "train30_reproduction")
        mean, std = predict_batched(model, data["test"]["X"], data["test"]["meta"])
        y = data["test"]["Y"][quantity][columns[quantity]].to_numpy(float)
        variant = VARIANTS[quantity]
        path = reference_results / variant / "predictions.parquet"
        ref = pd.read_parquet(path, columns=["season", "simbench_step", "bus", "y_true", "mean", "std"])
        ref = ref[ref["season"] == season]
        steps = data["test"]["meta"]["simbench_step"].astype(int).to_numpy()
        wide = {c: ref.pivot(index="simbench_step", columns="bus", values=c).reindex(index=steps,
                                                                                    columns=layout["target_buses"])
                for c in ("y_true", "mean", "std")}
        if any(frame.isna().any().any() for frame in wide.values()):
            raise RuntimeError(f"PhI-GPR {variant} does not cover all {season} test predictions.")
        ref_mean, ref_std, ref_y = (wide[c].to_numpy(float) for c in ("mean", "std", "y_true"))
        comparison[quantity] = {
            "reference_variant": variant,
            "reference_predictions_sha256": file_sha256(path),
            "n_predictions": int(y.size),
            "max_abs_diff_y_true": float(np.abs(y - ref_y).max()),
            "max_abs_diff_mean": float(np.abs(mean - ref_mean).max()),
            "max_abs_diff_std": float(np.abs(std - ref_std).max()),
            "max_rel_diff_std": float(np.abs(std / ref_std - 1).max()),
            "rmse_of_mean_difference": float(np.sqrt(np.mean((mean - ref_mean) ** 2))),
            "fit_seconds": seconds,
        }
        # Hyperparameters.
        h = model.hyperparameters()
        ref_h = pd.read_csv(reference_results / variant / "hyperparameters.csv")
        ref_h = ref_h[ref_h["season"] == season].iloc[0]
        ref_noise = pd.read_csv(reference_results / variant / "per_output_noise.csv")
        ref_noise = ref_noise[ref_noise["season"] == season].set_index("bus").loc[layout["target_buses"]]
        w = np.asarray(h["noise_levels"])
        hyper_rows.append({
            "season": season, "quantity": quantity,
            "constant_value": h["constant_value"], "constant_value_phi_gpr": float(ref_h["constant_value"]),
            "length_scale": h["length_scale"], "length_scale_phi_gpr": float(ref_h["rbf_length_scale"]),
            "noise_level_median": h["noise_level"], "noise_level_median_phi_gpr": float(ref_h["white_noise_level"]),
            "max_rel_diff_noise_levels": float(np.abs(w / ref_noise["noise_level"].to_numpy(float) - 1).max()),
            "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
            "log_marginal_likelihood_phi_gpr": float(ref_h["log_marginal_likelihood"]),
        })
        # Metrics in the original format.
        ref_metrics = pd.read_csv(reference_results / variant / "metrics.csv")
        ref_metrics = ref_metrics[(ref_metrics["season"] == season) & (ref_metrics["quantity"] == quantity)]
        for scope, cols in positions.items():
            ours = marginal_metrics(y[:, cols], mean[:, cols], std[:, cols])
            for metric in ("mae", "rmse", "coverage_95", "mean_interval_width_95"):
                value = ref_metrics[(ref_metrics["scope"] == scope) & (ref_metrics["metric"] == metric)]["value"]
                metric_rows.append({"season": season, "quantity": quantity, "scope": scope, "metric": metric,
                                    "reproduced": ours[metric], "phi_gpr": float(value.iloc[0]),
                                    "abs_diff": abs(ours[metric] - float(value.iloc[0]))})
        log(f"[{season}/{quantity}] reproduction: max |d mean| {comparison[quantity]['max_abs_diff_mean']:.2e}, "
            f"max rel |d std| {comparison[quantity]['max_rel_diff_std']:.2e}")
    hyper = pd.DataFrame(hyper_rows)
    metrics = pd.DataFrame(metric_rows)
    hyper.to_csv(out_dir / "hyperparameter_comparison.csv", index=False)
    metrics.to_csv(out_dir / "metrics_comparison.csv", index=False)
    comparison["max_abs_metric_difference"] = float(metrics["abs_diff"].max())
    write_json(out_dir / "reproduction_summary.json", comparison)
    return {k: (v if k == "checks" else v) for k, v in comparison.items()}
