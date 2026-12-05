"""Frozen protocol of the four-season heteroscedasticity experiment (version 2).

Every choice that could influence the selected variance models or the final
comparison is declared here, before any development run of the corrected
protocol and before any test data of any season is accessed. The values are
hashed into the freeze record; the evaluation phase refuses to run if this
file differs from the committed version recorded there.

Rationale and literature: ``docs/seasonal_heteroscedasticity_protocol.md``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math

PROTOCOL_VERSION = "seasonal-heteroscedasticity-protocol-v2"
QUANTITY = "vm_pu"
SEASONS = ("winter", "spring", "summer", "autumn")

# ---------------------------------------------------------------------------
# Data roles (unchanged split rule of the calibration pilot, per season)
# ---------------------------------------------------------------------------

# 30 PhI-GPR training days per season -> 25 GP-training days + 5 variance-model
# days (block-centre rule, ``timeline.calibration_split``); all other season days
# are test days. Development uses the first two roles only.
DEVELOPMENT_ROLES = ("train", "variance_model")
EVALUATION_ROLE = "test"

# ---------------------------------------------------------------------------
# Candidate features (unchanged from the definitions written before the
# winter protocol deviation; see docs/heteroscedasticity_protocol_deviation.md)
# ---------------------------------------------------------------------------

CANDIDATE_FEATURES = ("p_sum", "q_sum", "v_mean", "v_spread", "p_min", "log_v_lat")
# Every non-empty subset: the candidate set needs no judgement (and therefore
# cannot carry information from inspected data). Ordered by size, then by the
# order of CANDIDATE_FEATURES.
FEATURE_SETS = tuple(
    combo for k in range(1, len(CANDIDATE_FEATURES) + 1) for combo in itertools.combinations(CANDIDATE_FEATURES, k)
)
CLIP_FEATURES_TO_DEVELOPMENT_RANGE = True

# ---------------------------------------------------------------------------
# Model formulations
# ---------------------------------------------------------------------------

# log w_i(x) = log w0_i + c_i + z(x)^T (gamma + delta_i), w0_i = the GP's learned constant residual variance
STRUCTURES = ("shared", "partial", "independent")
STRUCTURE_RANK = {"shared": 1, "partial": 2, "independent": 3}

# Intercept (level) penalty lam_int: 0 = direct re-estimation of the level, inf = anchored to w0_i.
INTERCEPT_PENALTY_PATH = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, math.inf)
# Slope penalties: one value per decade. 1e-5 is practically unpenalized and
# 1e2 practically the constant model, so the path spans both limits and the
# CV-minimum cannot be an artefact of a truncated grid.
SLOPE_PENALTY_PATH = tuple(10.0 ** p for p in range(-5, 3))

# ---------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------

CV_SCHEME = "leave-one-variance-model-day-out"
SELECTION_SCORE = "nlpd"
# Continuous penalties: the value with the minimum mean LODO score (for the
# partial structure lam_shared is profiled from the shared structure with the
# same features and intercept treatment, then lam_dev is minimized).
PENALTY_RULE = "cv_min"
# Discrete model classes (feature set x structure x intercept treatment), each
# at its CV-optimal penalty: the simplest class whose paired day-wise mean
# difference to the best class is within ONE_SE_MULTIPLIER standard errors.
CLASS_RULE = "one_se_simplest"
ONE_SE_MULTIPLIER = 1.0
# Simplicity order: structure, then number of features, then anchoring
# (anchored < Stage-A level < direct), then mean CV score, then label.
ANCHORING_RANK = {"anchored": 0, "stage_a": 1, "direct": 2}
# Heteroscedasticity verdict on the development data: B beats the constant
# model with the same intercept treatment by more than one SE (paired days).
VERDICT_SE = 1.0

# ---------------------------------------------------------------------------
# Configurations compared on the test days
# ---------------------------------------------------------------------------

CONFIGURATIONS = {
    "A_homoscedastic": "GP with zero-injection inputs and its learned constant residual variance w0_i",
    "B_heteroscedastic": "same GP; w0_i replaced by the selected input-dependent w_i(x)",
    "C_constant_refit": "same GP; w0_i replaced by a constant re-estimated by Gaussian ML on the 5 variance-model days",
    "D1_cv_best": "diagnostic: the class with the best LODO score (no simplicity rule), at its CV-optimal penalty",
    "D2_variance_matched_B": "diagnostic: B's w_i(x) times one scalar per season so that the mean predictive "
                             "variance over the season's test predictions equals A's (uses predicted variances only)",
}
PRIMARY_CONTRAST = ("B_heteroscedastic", "A_homoscedastic")
SECONDARY_CONTRASTS = (
    ("B_heteroscedastic", "C_constant_refit"),
    ("C_constant_refit", "A_homoscedastic"),
    ("D2_variance_matched_B", "A_homoscedastic"),
    ("B_heteroscedastic", "D2_variance_matched_B"),
    ("D1_cv_best", "A_homoscedastic"),
)

# ---------------------------------------------------------------------------
# Evaluation plan (pre-registered)
# ---------------------------------------------------------------------------

PRIMARY_SCORE = "nlpd"
PRIMARY_SCOPE = "all_predicted_buses"
SECONDARY_SCORES = ("crps", "coverage_95", "mean_interval_width_95", "z_rms", "mae", "rmse")
SCOPES = ("all_predicted_buses", "measured", "unmeasured")
COVERAGE_LEVELS = (0.5, 0.9, 0.95)
ALPHA = 0.05
MULTIPLE_TESTING = "holm"  # over the four per-season primary tests
# Day-level inference on date-ordered daily score differences:
HAC_KERNEL = "bartlett"  # Newey-West


def hac_lag(n_days):
    """Newey-West rule-of-thumb lag floor(4 (n/100)^(2/9))."""
    return int(math.floor(4.0 * (n_days / 100.0) ** (2.0 / 9.0)))


def block_length(n_days):
    """Moving-block bootstrap block length round(n^(1/3))."""
    return max(1, int(round(n_days ** (1.0 / 3.0))))


BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261207
# Operating-condition strata. Thresholds are quantiles of the season's
# development days (GP-training + variance-model days, clean power flow),
# computed in the development phase and frozen; test data never set them.
STRATUM_QUANTILES = {"load_tertiles": (1 / 3, 2 / 3), "min_voltage_tertiles": (1 / 3, 2 / 3)}
PV_ZERO_THRESHOLD_MW = 1e-9  # PV "zero" below this; "high" above the development median of positive PV
# Reverse power flow (primary definition): active power at the HV side of the
# MV/LV transformer below zero (export to the MV grid), from the clean power flow.
REVERSE_FLOW_DEFINITION = "res_trafo.p_hv_mw < 0"
REVERSE_FLOW_SECONDARY = "sum of res_bus.p_mw over the 43 LV target buses < 0 (aggregated net LV demand)"
TIME_OF_DAY_BLOCKS_HOURS = (0, 6, 12, 18, 24)


def as_dict():
    return {
        "protocol_version": PROTOCOL_VERSION,
        "quantity": QUANTITY,
        "seasons": list(SEASONS),
        "candidate_features": list(CANDIDATE_FEATURES),
        "n_feature_sets": len(FEATURE_SETS),
        "clip_features_to_development_range": CLIP_FEATURES_TO_DEVELOPMENT_RANGE,
        "structures": list(STRUCTURES),
        "intercept_penalty_path": [("inf" if math.isinf(x) else x) for x in INTERCEPT_PENALTY_PATH],
        "slope_penalty_path": list(SLOPE_PENALTY_PATH),
        "cv_scheme": CV_SCHEME,
        "selection_score": SELECTION_SCORE,
        "penalty_rule": PENALTY_RULE,
        "class_rule": CLASS_RULE,
        "one_se_multiplier": ONE_SE_MULTIPLIER,
        "simplicity_order": ["structure", "n_features", "anchoring", "cv_score", "label"],
        "verdict_se": VERDICT_SE,
        "configurations": CONFIGURATIONS,
        "primary_contrast": list(PRIMARY_CONTRAST),
        "secondary_contrasts": [list(c) for c in SECONDARY_CONTRASTS],
        "primary_score": PRIMARY_SCORE,
        "primary_scope": PRIMARY_SCOPE,
        "secondary_scores": list(SECONDARY_SCORES),
        "scopes": list(SCOPES),
        "alpha": ALPHA,
        "multiple_testing": MULTIPLE_TESTING,
        "hac_kernel": HAC_KERNEL,
        "hac_lag_rule": "floor(4 (n/100)^(2/9))",
        "block_length_rule": "round(n^(1/3))",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "stratum_quantiles": {k: list(v) for k, v in STRATUM_QUANTILES.items()},
        "pv_zero_threshold_mw": PV_ZERO_THRESHOLD_MW,
        "reverse_flow_definition": REVERSE_FLOW_DEFINITION,
        "reverse_flow_secondary": REVERSE_FLOW_SECONDARY,
        "time_of_day_blocks_hours": list(TIME_OF_DAY_BLOCKS_HOURS),
    }


def protocol_hash():
    return hashlib.sha256(json.dumps(as_dict(), sort_keys=True).encode()).hexdigest()
