"""Experiment configuration.

Everything above the "Calibration experiment" block is copied from PhI-GPR
(``seasonal/config.py`` @ d8f7825) and must not be changed: it defines the
network, the sensor placement, the measurement-noise model, the seasonal day
ranges, the original 30-day training split and the GP numerics.

The calibration experiment adds a 25/5 split of the original training days, a
variance-scaling calibration and a residual-correlation layer. All four seasons
are defined; ``ENABLED_SEASONS`` controls which ones are run. The pilot runs
winter only.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Provenance of the reproduced experiment
# ---------------------------------------------------------------------------

SOURCE_REPOSITORY = "https://github.com/firatuygarozcan/PhI-GPR"
SOURCE_BRANCH = "audit/physical-consistency-steps-1-2"
SOURCE_COMMIT = "d8f78257ed6aba9ce2340cf105040f9c32ebf33e"

# ---------------------------------------------------------------------------
# Network and measurements (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------

NETWORK = "1-LV-semiurb4--2-sw"
SENSOR_RATIO = 0.30
SENSOR_SEED = 42
MEASUREMENTS = ["p_mw", "q_mvar", "vm_pu"]
RESOLUTION_MINUTES = 15

# ---------------------------------------------------------------------------
# Seasons and the original training split (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------

# Days are day-of-year values of the original 2016 SimBench timeline. Winter is
# split into Jan-Feb and December but belongs to one model.
N_TRAINING_DAYS_PER_SEASON = 30
TEST_BATCH_DAYS = 7
SEASON_DAY_RANGES = {
    "winter": [(1, 60), (336, 366)],
    "spring": [(61, 152)],
    "summer": [(153, 244)],
    "autumn": [(245, 335)],
}
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]
SEASON_LABELS = {"winter": "Winter", "spring": "Spring", "summer": "Summer", "autumn": "Autumn"}

# Seasons this repository runs. Adding "spring" etc. later needs no other change.
ENABLED_SEASONS = ["winter"]

# ---------------------------------------------------------------------------
# GP numerics (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------

KERNEL_RUN_LABEL = "constant_rbf_white_alpha1e-10"
GPR_ALPHA = 1e-10
# The per-output-noise variant of PhI-GPR (shared kernel (c, l), one learned
# noise level w_i per output bus, warm start from the fitted shared model).
NOISE_MODEL = "per_output"

# ---------------------------------------------------------------------------
# Power flow / angle reference (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------

CALCULATE_VOLTAGE_ANGLES = True
ANGLE_REL_MAX_ABS_DEGREE = 5.0

# Each target has its own shared-kernel multi-output GP on the same inputs.
TARGETS = ["vm_pu", "va_rel_degree"]
REFERENCE_MODELS = ["bus_mean", "ridge"]

# ---------------------------------------------------------------------------
# Measurement noise (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------

USE_MEASUREMENT_NOISE = True
P_RELATIVE_STD = 0.01 / 3
Q_RELATIVE_STD = 0.01 / 3
V_RELATIVE_STD = 0.005 / 3
ANGLE_STD_DEGREE = 0.05
TRAIN_NOISE_SEED = 7001
TEST_NOISE_SEED = 8001

# ---------------------------------------------------------------------------
# Calibration experiment (new in GPR_Calibration)
# ---------------------------------------------------------------------------

# Five of the 30 original training days are held out for calibration; the GP
# is trained on the other 25. The 30 days and the test days are unchanged.
N_CALIBRATION_DAYS = 5
CALIBRATION_DAY_RULE = "block_centre"
# Calibration days keep the noisy inputs they had as original training days
# (TRAIN_NOISE_SEED); the test days keep TEST_NOISE_SEED.
CALIBRATION_NOISE_SEED = TRAIN_NOISE_SEED

# Variance scaling sigma_cal = a_i * sigma.
CALIBRATION_MODELS = ("global", "per_bus")
# Per-bus factors are selected over the global one only if their leave-one-
# calibration-day-out NLPD gain exceeds this many standard errors.
PER_BUS_SELECTION_SE = 1.0

# Residual correlation (separate 43 x 43 matrices for |V| and theta).
CORRELATION_ESTIMATOR = "ledoit_wolf"
# Shrinkage intensities for the leave-one-day-out check: 0 and a log grid
# 1e-6 ... 1 with six points per decade (the optimum can lie far below 0.01).
CORRELATION_CV_GRID = (0.0,) + tuple(float(f"{10 ** (-6 + i / 6):.6g}") for i in range(37))
CORRELATION_MIN_EIGENVALUE = 1e-6

# Probabilistic scores.
GAUSSIAN_95_MULTIPLIER = 1.96
COVERAGE_LEVELS = (0.5, 0.9, 0.95)
ENERGY_SCORE_SAMPLES = 1000
VARIOGRAM_ORDER = 0.5
PROPAGATION_SAMPLES = 200
RANDOM_SEED = 20261201

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "outputs"  # caches, checkpoints (git-ignored)
RESULTS_ROOT = REPO_ROOT / "results"  # versioned exports, one folder per season
