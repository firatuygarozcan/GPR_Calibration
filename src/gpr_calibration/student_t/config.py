"""Fixed settings of the post-hoc Student-t experiment (see PROTOCOL.md)."""

from __future__ import annotations

from pathlib import Path

from ..config import RESULTS_ROOT

EXPERIMENT = "student_t_posthoc"
SEASON = "winter"

# Source of Model B (frozen GP1 trained on 15 days) and its predictions.
SOURCE_BRANCH = "experiment/two-stage-residual-gp"
SOURCE_COMMIT = "57963f4c37cc3666eb67f28d3da1c1d80df6dc06"
SOURCE_DIR = "results/two_stage_residual_gp/winter"
SOURCE_FILES = {
    "checkpoint": "checkpoints/voltage_gp1_15days_per_output.pth",
    "calibration_arrays": "predictions/development_arrays.npz",
    "test_arrays": "predictions/test_predictions.npz",
    "frozen_record": "frozen_record.json",
    "manifest": "manifest.json",
    "pooled_metrics": "metrics/pooled_metrics.csv",
}
ZI_SOURCE_COMMIT = "e902c52fcd88b25509c4b242d6a55fa9ad966a99"
ZI_SHA256 = "5c8d5dab0fafa5c1d4a7dadd79e87652d5af7616fcc05c876836e29fe1c1dd8d"
EXPECTED_ZERO_INJECTION_BUSES = (2, 15, 18, 38)
N_CALIBRATION_DAYS = 15

# Reproduction tolerances of the reused predictions.
MEAN_ATOL = 1e-12
VARIANCE_RTOL = 1e-9

# Predictive distributions.
MODELS = ("G", "G_c", "T")
MODEL_LABELS = {
    "G": "G: Gaussian GPR (original)",
    "G_c": "G_c: Gaussian, global scale",
    "T": "T: Student-t",
}
NU_BOUNDS = (2.001, 1000.0)
K_BOUNDS = (0.01, 100.0)
NU_START = 8.0
K_START = 1.0
NU_PROFILE_GRID = (2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0,
                   100.0, 300.0, 1000.0)

# Evaluation.
COVERAGE_LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
RELIABILITY_LEVELS = tuple(round(0.05 * i, 2) for i in range(1, 20)) + (0.975, 0.99, 0.995)
EXCEEDANCE_THRESHOLDS = (1.0, 2.0, 3.0, 4.0, 5.0)
PIT_BINS = 20
SCOPES = ("all_buses", "unmeasured", "measured")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261208
COMPARISONS = (("T", "G"), ("T", "G_c"), ("G_c", "G"))

# Same representative days and buses as the two-stage experiment.
REPRESENTATIVE_DAYS = {"min_load": 37, "median_load": 345, "max_load": 12}
REPRESENTATIVE_DAY_RANKS = {"min_load": 0, "median_load": 30, "max_load": 60}
REPRESENTATIVE_BUSES = {"unmeasured, largest dev. RMSE": 39, "unmeasured, smallest dev. RMSE": 29,
                        "measured, largest dev. RMSE": 40}


def experiment_root(root=RESULTS_ROOT):
    return Path(root) / EXPERIMENT


def results_directory(season=SEASON, root=RESULTS_ROOT):
    return experiment_root(root) / season
