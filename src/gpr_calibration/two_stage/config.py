"""Constants of the two-stage residual-GP experiment (fixed in PROTOCOL.md before testing)."""

from __future__ import annotations

import math

from ..config import RESULTS_ROOT
from ..dataset import VOLTAGE
from ..models.shared_kernel import DEFAULT_KERNEL_SPEC

EXPERIMENT = "two_stage_residual_gp"
RESULT_FORMAT_VERSION = "gpr_calibration_two_stage_residual_gp_v1"
SEASON = "winter"
QUANTITY = VOLTAGE

# The 30 original training days are split into 15 blocks of 2 (block-centre rule):
# block centres -> residual days (GP2), the other day of each block -> GP1.
N_RESIDUAL_DAYS = 15
EXPECTED_ZERO_INJECTION_BUSES = (2, 15, 18, 38)

# GP2 uses the repository's default KernelSpec (bounds and start values), like GP1.
GP2_KERNEL_SPEC = DEFAULT_KERNEL_SPEC
GP2_TARGET_LABEL = "squared |V| prediction error"
RESIDUAL_COLUMN_SUFFIX = "_sq_error"

# Positivity safeguard: v_floor_i = w_min * s1_i^2 (w_min = lower White-Noise bound of KernelSpec).
VARIANCE_FLOOR_W_MIN = float(DEFAULT_KERNEL_SPEC.noise_level_bounds[0])

# Models.
MODEL_A = "A"
MODEL_B = "B"
MODEL_C = "C"
MODELS = (MODEL_A, MODEL_B, MODEL_C)
MODEL_DESCRIPTIONS = {
    MODEL_A: "GP1 trained on 30 days, original GPR uncertainty (latent variance + learned White Noise)",
    MODEL_B: "GP1 trained on 15 days, original GPR uncertainty (latent variance + learned White Noise)",
    MODEL_C: "GP1 trained on 15 days (mean of B), variance = GP2 mean trained on 15 held-out residual days",
}

# Evaluation (pre-specified).
SCOPES = ("all_buses", "unmeasured", "measured")
COVERAGE_LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
RELIABILITY_LEVELS = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.99,)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261208
CALIBRATION_BINS = 10
DAILY_RMS_Z_BAND = (0.8, 1.25)
MATCH_DELTA_FACTOR = 0.1
SIGMA_RATIO_EDGES = (1.0, 1.1, 1.25, 1.5, 2.0, math.inf)
REPRESENTATIVE_DAY_RANK = {"min_load": 0, "median_load": 30, "max_load": 60}  # ranks among the 61 test days


def results_directory(season=SEASON, root=RESULTS_ROOT):
    return root / EXPERIMENT / season


def checkpoint_directory(season=SEASON, root=RESULTS_ROOT):
    return results_directory(season, root) / "checkpoints"
