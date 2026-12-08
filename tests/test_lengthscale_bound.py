"""Length-scale upper-bound experiment: helpers and integrity of the exported results."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from gpr_calibration.lengthscale_bound import evaluation as lev
from gpr_calibration.lengthscale_bound import training as tr
from gpr_calibration.lengthscale_bound.config import (
    CONSTRAINED_KERNEL_SPEC,
    LENGTH_SCALE_UPPER_BOUND,
    MODEL_B,
    MODEL_L,
    results_directory,
)
from gpr_calibration.models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from gpr_calibration.models.shared_kernel import DEFAULT_KERNEL_SPEC

ZI_SOURCE_SHA256 = "5c8d5dab0fafa5c1d4a7dadd79e87652d5af7616fcc05c876836e29fe1c1dd8d"


def test_reused_zero_injection_module_is_verbatim():
    path = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "two_stage" / "zero_injection.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ZI_SOURCE_SHA256


def test_only_the_length_scale_upper_bound_changes():
    changed = {k for k, v in asdict(CONSTRAINED_KERNEL_SPEC).items() if v != asdict(DEFAULT_KERNEL_SPEC)[k]}
    assert changed == {"length_scale_bounds"}
    assert CONSTRAINED_KERNEL_SPEC.length_scale_bounds == (DEFAULT_KERNEL_SPEC.length_scale_bounds[0], 18.0)
    assert CONSTRAINED_KERNEL_SPEC.length_scale == 1.0  # start value unchanged


def _toy_model(length_scale=1.5):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    Y = pd.DataFrame(np.column_stack([np.sin(X["a"]), np.cos(X["b"]) + 0.1 * rng.normal(size=60)]),
                     columns=["y1", "y2"])
    model = PerOutputNoiseDSSEGaussianProcess(verbose=False)
    model.fit(X, Y, hyperparameters={"constant_value": 1.3, "length_scale": length_scale,
                                     "noise_levels": [0.02, 0.05]})
    return model


def test_lml_decomposition_sums_to_the_log_marginal_likelihood():
    model = _toy_model()
    terms = tr.lml_terms(model)
    assert math.isclose(terms["lml"].sum(), model.model.log_marginal_likelihood(), rel_tol=1e-10)
    assert math.isclose(terms["lml"].sum(), model.model.reference_log_marginal_likelihood(), rel_tol=1e-8)
    assert np.all(terms["effective_dof"] > 0) and np.all(terms["effective_dof"] < terms["n_train"])
    # a shorter length scale is a more flexible prior: more effective degrees of freedom
    assert np.all(tr.lml_terms(_toy_model(0.5))["effective_dof"] > terms["effective_dof"])


def test_columnwise_spearman_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(200, 4)), rng.normal(size=(200, 4))
    a[:50] = a[50:100]  # ties
    expected = [stats.spearmanr(a[:, j], b[:, j]).statistic for j in range(4)]
    assert np.allclose(lev.spearman_by_bus(a, b), expected, atol=1e-12)


def _toy_layout(n=4):
    return {"target_buses": list(range(1, n + 1)), "measured_buses": [2], "bus_names": {i: f"b{i}" for i in range(1, n + 1)}}


def test_bootstrap_extra_observed_row_equals_direct_computation():
    rng = np.random.default_rng(2)
    days = np.repeat(np.arange(5), 30)
    y = rng.normal(size=(150, 4))
    preds = {MODEL_L: (y + rng.normal(scale=1.1, size=y.shape), rng.uniform(0.8, 1.2, size=y.shape)),
             MODEL_B: (y + rng.normal(scale=1.0, size=y.shape), rng.uniform(0.5, 1.5, size=y.shape))}
    boot = lev.bootstrap_extra(preds, y, days, _toy_layout(), n_rep=20).set_index(["scope", "metric"])
    e_l, e_b = y - preds[MODEL_L][0], y - preds[MODEL_B][0]
    rmse = lambda e: np.sqrt((e ** 2).mean())  # noqa: E731
    assert math.isclose(boot.loc[("all_buses", "relative_rmse_change"), "difference"], rmse(e_l) / rmse(e_b) - 1,
                        rel_tol=1e-12)
    rho = {m: np.median([stats.spearmanr(sd[:, j], np.abs(y[:, j] - mu[:, j])).statistic for j in range(4)])
           for m, (mu, sd) in preds.items()}
    assert math.isclose(boot.loc[("all_buses", "bus_median_spearman_sigma_abs_error"), "difference"],
                        rho[MODEL_L] - rho[MODEL_B], rel_tol=1e-9, abs_tol=1e-12)


def test_variance_tables_latent_share():
    v_lat = np.array([[1.0, 0.0], [3.0, 2.0]])
    w = np.array([1.0, 2.0])
    pooled, per_bus = lev.variance_tables({MODEL_B: (v_lat, w)}, _toy_layout(2))
    row = pooled[pooled["scope"] == "all_buses"].iloc[0]
    assert math.isclose(row["latent_share_of_mean_variance"], 6.0 / 12.0)
    assert math.isclose(per_bus.iloc[0]["latent_share_of_mean_variance"], 2.0 / 3.0)


def test_add_log_ratio():
    frame = pd.DataFrame({"realized_rmse_ratio": [1.21], "predicted_sigma_ratio": [1.1]})
    assert math.isclose(lev.add_log_ratio(frame)["log_r_over_log_s"].iloc[0], 2.0)


# ---------------------------------------------------------------------------
# Exported results
# ---------------------------------------------------------------------------

OUT = results_directory()
trained = pytest.mark.skipif(not (OUT / "frozen_record.json").exists(), reason="training stage has not been run")
evaluated = pytest.mark.skipif(not (OUT / "manifest.json").exists(), reason="evaluation stage has not been run")


@trained
def test_frozen_record_hashes_and_constraint():
    with open(OUT / "frozen_record.json", encoding="utf-8") as file:
        frozen = json.load(file)
    protocol = OUT.parent / "PROTOCOL.md"
    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == frozen["protocol_sha256"]
    for info in list(frozen["checkpoints"].values()) + list(frozen["baseline"]["checkpoints"].values()) \
            + list(frozen["baseline"]["extracted_predictions"].values()):
        assert hashlib.sha256((OUT / info["file"]).read_bytes()).hexdigest() == info["sha256"]
    l18 = frozen["training_summary"][MODEL_L]
    assert l18["length_scale"] <= LENGTH_SCALE_UPPER_BOUND * (1 + 1e-12)
    assert frozen["single_change"]["length_scale_bounds"] == [0.01, 18.0]
    assert all(frozen["training_data_identical"].values())
    with open(OUT / "inputs" / "provenance.json", encoding="utf-8") as file:
        prov = json.load(file)
    assert all(v is not False for v in prov["checks"].values())
    model = PerOutputNoiseDSSEGaussianProcess.load(OUT / frozen["checkpoints"]["per_output"]["file"])
    assert model.kernel_spec == CONSTRAINED_KERNEL_SPEC


@evaluated
def test_evaluation_outputs_are_consistent():
    pooled = pd.read_csv(OUT / "metrics" / "test_days" / "pooled_metrics.csv")
    assert set(pooled["model"]) == {MODEL_B, MODEL_L}
    source = pd.read_csv(OUT / "inputs" / "source_pooled_metrics.csv")
    for scope in ("all_buses", "unmeasured", "measured"):
        mine = pooled[(pooled["model"] == MODEL_B) & (pooled["scope"] == scope)].iloc[0]
        src = source[(source["model"] == "B") & (source["scope"] == scope) & (source["subset"] == "all_predictions")].iloc[0]
        for col in ("rmse", "mae", "nlpd", "crps", "coverage_95"):
            assert math.isclose(mine[col], src[col], rel_tol=1e-9)
    with open(OUT / "validation" / "evaluation_checks.json", encoding="utf-8") as file:
        checks = json.load(file)
    assert all(v is not False for v in checks.values())


def test_report_table_escapes_pipes():
    from gpr_calibration.lengthscale_bound.report import _table

    text = _table(["quantity", "value"], [["|log RMS z|", 1]])
    assert text.splitlines()[2] == "| \\|log RMS z\\| | 1 |"


@evaluated
def test_report_criteria_follow_the_protocol_rules():
    from gpr_calibration.lengthscale_bound.report import Results, criteria

    results = Results(OUT)
    for day_set in ("calibration", "test"):
        crit = criteria(results, day_set)
        boot = pd.read_csv(OUT / "metrics" / f"{day_set}_days" / "bootstrap_differences.csv")
        boot = boot[boot["scope"] == "all_buses"].set_index("metric")
        assert crit["a"] == (boot.loc["relative_rmse_change", "ci95_high"] <= 0.02)
        assert crit["b"] == all(boot.loc[m, "ci95_low"] <= 0 for m in ("nlpd", "crps", "abs_log_rms_z"))
        assert crit["conclusion"] == (crit["a"] and crit["b"] and crit["c"])
