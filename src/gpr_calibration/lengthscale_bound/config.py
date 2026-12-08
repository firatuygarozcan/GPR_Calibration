"""Constants of the length-scale upper-bound experiment (fixed in PROTOCOL.md before training)."""

from __future__ import annotations

from dataclasses import replace

from ..config import RESULTS_ROOT
from ..models.shared_kernel import DEFAULT_KERNEL_SPEC

EXPERIMENT = "lengthscale_upper_bound_18"
SEASON = "winter"

# The single methodological change. Everything else (c and w bounds, start c = 1, l = 1, w = 1e-3) is the default.
LENGTH_SCALE_UPPER_BOUND = 18.0
CONSTRAINED_KERNEL_SPEC = replace(DEFAULT_KERNEL_SPEC,
                                  length_scale_bounds=(DEFAULT_KERNEL_SPEC.length_scale_bounds[0],
                                                       LENGTH_SCALE_UPPER_BOUND))
TARGET_LABEL = "voltage magnitude"  # label used by pipeline.fit_gp for |V|
CONSTRAINED_TAG = "gp1_15days_ls18"
BOUND_RTOL = 1e-5  # repository bound-flag tolerance

MODEL_B = "B"
MODEL_L = "L18"
MODELS = (MODEL_B, MODEL_L)
MODEL_LABELS = {MODEL_B: "B: unconstrained (Model B)", MODEL_L: "L18: length scale ≤ 18"}
COMPARISON = ((MODEL_L, MODEL_B),)

# Source of the reused Model B.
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
REPRESENTATIVE_DAYS = {"min_load": 37, "median_load": 345, "max_load": 12}
NON_INFERIORITY_RMSE = 0.02  # criterion (a)


def experiment_root(root=RESULTS_ROOT):
    return root / EXPERIMENT


def results_directory(season=SEASON, root=RESULTS_ROOT):
    return experiment_root(root) / season
