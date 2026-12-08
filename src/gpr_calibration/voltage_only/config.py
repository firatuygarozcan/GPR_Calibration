"""Constants of the voltage-only normalization ablation (fixed in PROTOCOL.md before training)."""

from __future__ import annotations

from ..config import RESULTS_ROOT
from ..models.shared_kernel import DEFAULT_KERNEL_SPEC

EXPERIMENT = "voltage_only_normalization"
SEASON = "winter"
TARGET_LABEL = "voltage magnitude"  # label used by pipeline.fit_gp for |V|

# Scaling modes. "standardize": per-feature (inputs) or per-output (outputs) mean and population SD.
# "raw": inputs in p.u.; "center": outputs in p.u. minus their training mean. Both are implemented as an exact
# reparameterization with one common training-data scalar (see preprocessing.py and PROTOCOL.md section 4).
STANDARDIZE, RAW, CENTER = "standardize", "raw", "center"

MODEL_A, MODEL_B, MODEL_C, MODEL_D, MODEL_E = "A", "B", "C", "D", "E"
MODELS = (MODEL_A, MODEL_B, MODEL_C, MODEL_D, MODEL_E)
TRAINED_MODELS = (MODEL_B, MODEL_C, MODEL_D, MODEL_E)
CONFIGURATIONS = {
    MODEL_A: {"inputs": "P, Q, V", "input_scaling": STANDARDIZE, "output_scaling": STANDARDIZE},
    MODEL_B: {"inputs": "V only", "input_scaling": STANDARDIZE, "output_scaling": STANDARDIZE},
    MODEL_C: {"inputs": "V only", "input_scaling": RAW, "output_scaling": STANDARDIZE},
    MODEL_D: {"inputs": "V only", "input_scaling": STANDARDIZE, "output_scaling": CENTER},
    MODEL_E: {"inputs": "V only", "input_scaling": RAW, "output_scaling": CENTER},
}
MODEL_LABELS = {
    MODEL_A: "A: P, Q, V | std. inputs | std. outputs",
    MODEL_B: "B: V | std. inputs | std. outputs",
    MODEL_C: "C: V | raw p.u. inputs | std. outputs",
    MODEL_D: "D: V | std. inputs | centred outputs",
    MODEL_E: "E: V | raw p.u. inputs | centred outputs",
}
# (left, right): differences are left - right.
COMPARISONS = ((MODEL_B, MODEL_A), (MODEL_C, MODEL_B), (MODEL_D, MODEL_B), (MODEL_E, MODEL_C), (MODEL_E, MODEL_D))
COMPARISON_MEANING = {
    (MODEL_B, MODEL_A): "removing P and Q inputs",
    (MODEL_C, MODEL_B): "input standardization (standardized outputs)",
    (MODEL_D, MODEL_B): "output standardization (standardized inputs)",
    (MODEL_E, MODEL_C): "output standardization (raw p.u. inputs)",
    (MODEL_E, MODEL_D): "input standardization (mean-centred outputs)",
}

# The repository's default specification in internal units for every trained model (the scale adaptation is the
# reparameterization, not a change of these numbers).
KERNEL_SPEC = DEFAULT_KERNEL_SPEC
BOUND_RTOL = 1e-5  # repository bound-flag tolerance

# Validation of the optimizer start (never used to select a model): shared-stage restarts from these internal
# length scales; c and w start at the defaults.
RESTART_LENGTH_SCALES = (0.1, 10.0)
# Jitter sensitivity: predictions recomputed at the fitted hyperparameters with alpha multiplied by these factors.
JITTER_FACTORS = (0.0, 100.0)
EQUIVALENCE_RTOL = 1e-9

# Source of Model A (the unconstrained 15-day GP1 = "Model B" of the two-stage experiment).
SOURCE_BRANCH = "experiment/two-stage-residual-gp"
SOURCE_COMMIT = "57963f4c37cc3666eb67f28d3da1c1d80df6dc06"
SOURCE_DIR = "results/two_stage_residual_gp/winter"
SOURCE_FILES = {
    "checkpoint_per_output": "checkpoints/voltage_gp1_15days_per_output.pth",
    "checkpoint_shared": "checkpoints/voltage_gp1_15days_shared.pth",
    "frozen_record": "frozen_record.json",
    "manifest": "manifest.json",
    "development_arrays": "predictions/development_arrays.npz",
    "test_arrays": "predictions/test_predictions.npz",
    "pooled_metrics": "metrics/pooled_metrics.csv",
}
MEAN_ATOL = 1e-12
VARIANCE_RTOL = 1e-9

DAY_SETS = ("calibration", "test")
PRIMARY_DAY_SET = "calibration"
REPRESENTATIVE_TEST_DAYS = {"min_load": 37, "median_load": 345, "max_load": 12}
REPRESENTATIVE_CALIBRATION_RANK = {"min_load": 0, "median_load": 7, "max_load": 14}  # ranks among the 15 days
REPRESENTATIVE_BUSES = {"unmeasured_largest_dev_rmse": 39, "unmeasured_smallest_dev_rmse": 29,
                        "measured_largest_dev_rmse": 40}
PAIRWISE_DISTANCE_MAX_ROWS = None  # all 1440 training rows (1,036,080 pairs)


def experiment_root(root=RESULTS_ROOT):
    return root / EXPERIMENT


def results_directory(season=SEASON, root=RESULTS_ROOT):
    return experiment_root(root) / season
