"""Voltage-only normalization ablation: scaling reparameterization, ranking metrics and exported results."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from gpr_calibration.voltage_only import evaluation as vev
from gpr_calibration.voltage_only import training as tr
from gpr_calibration.voltage_only.config import (CENTER, CONFIGURATIONS, MODELS, RAW, STANDARDIZE, TRAINED_MODELS,
                                                 experiment_root, results_directory)
from gpr_calibration.voltage_only.preprocessing import (ScaledPerOutputGP, ScaledSharedGP, common_scale,
                                                         feature_diagnostics, physical_hyperparameters)

ZI_SOURCE_SHA256 = "5c8d5dab0fafa5c1d4a7dadd79e87652d5af7616fcc05c876836e29fe1c1dd8d"
OUT = results_directory()


def _data(n=70, equal_input_scales=False, equal_output_scales=False, seed=0):
    rng = np.random.default_rng(seed)
    scales = np.ones(3) * 2e-3 if equal_input_scales else np.array([1.5e-3, 2.5e-3, 4e-3])
    X = pd.DataFrame(1.02 + rng.normal(size=(n, 3)) * scales, columns=["bus_1_vm_pu", "bus_2_vm_pu", "bus_3_vm_pu"])
    z = (X.to_numpy() - 1.02) / 2e-3
    out_scales = np.ones(2) * 2e-3 if equal_output_scales else np.array([1.2e-3, 3.5e-3])
    Y = np.column_stack([np.sin(z[:, 0]) + 0.5 * z[:, 1], np.cos(z[:, 2]) - 0.3 * z[:, 0]])
    Y = (Y - Y.mean(axis=0)) / Y.std(axis=0) * out_scales + 1.01 + 2e-5 * rng.normal(size=(n, 2))
    if equal_output_scales:
        Y = (Y - Y.mean(axis=0)) / Y.std(axis=0) * 2e-3 + 1.01
    return X, pd.DataFrame(Y, columns=["bus_10_vm_pu", "bus_11_vm_pu"])


THETA = np.log([1.7, 1.3, 0.02, 0.07])


def _fit(name, X, Y, theta=THETA):
    i, o = CONFIGURATIONS[name]["input_scaling"], CONFIGURATIONS[name]["output_scaling"]
    return ScaledPerOutputGP(i, o, verbose=False).fit(X, Y, theta=theta)


def test_reused_zero_injection_module_is_verbatim():
    path = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "two_stage" / "zero_injection.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ZI_SOURCE_SHA256


def test_configurations_follow_the_protocol_table():
    assert MODELS == ("A", "B", "C", "D", "E")
    expected = {"A": (STANDARDIZE, STANDARDIZE), "B": (STANDARDIZE, STANDARDIZE), "C": (RAW, STANDARDIZE),
                "D": (STANDARDIZE, CENTER), "E": (RAW, CENTER)}
    assert {m: (c["input_scaling"], c["output_scaling"]) for m, c in CONFIGURATIONS.items()} == expected


def test_standardize_modes_are_the_repository_class_bit_for_bit():
    X, Y = _data()
    ours = _fit("B", X, Y)
    reference = PerOutputNoiseDSSEGaussianProcess(verbose=False).fit(X, Y, theta=THETA)
    assert np.array_equal(ours.model.train_x.numpy(), reference.model.train_x.numpy())
    assert np.array_equal(ours.model.train_y.numpy(), reference.model.train_y.numpy())
    for a, b in zip(ours.predict(X), reference.predict(X)):
        assert np.array_equal(a.to_numpy(), b.to_numpy())


@pytest.mark.parametrize("name", TRAINED_MODELS)
def test_reparameterization_equals_the_literal_pu_model(name):
    """Kernel, LML (with the output Jacobian) and predictions agree with an independent p.u. implementation."""
    X, Y = _data()
    model = _fit(name, X, Y)
    check = tr.literal_pu_check(model, X, Y, name, query_rows=20)
    assert check["passed"]
    assert check["translation_max_abs_diff"] <= 1e-12


def test_raw_inputs_use_one_common_scalar_and_keep_relative_weights():
    X, Y = _data()
    model = _fit("C", X, Y)
    s = common_scale(X.to_numpy().var(axis=0))
    assert np.allclose(model.scaler.scale_, s, rtol=1e-14)
    u = model.model.train_x.numpy()
    assert np.allclose(u.std(axis=0) / u.std(axis=0)[0], X.std(ddof=0).to_numpy() / X.std(ddof=0).iloc[0], rtol=1e-12)
    phys = physical_hyperparameters(model, RAW)
    assert math.isclose(phys["length_scale_pu"], 1.3 * s, rel_tol=1e-12)


def test_centred_outputs_use_one_common_scalar():
    X, Y = _data()
    model = _fit("D", X, Y)
    s_y = common_scale(Y.to_numpy().var(axis=0))
    assert np.allclose(model.y_train_std_, s_y, rtol=1e-14)
    phys = physical_hyperparameters(model, STANDARDIZE)
    assert np.allclose(phys["signal_variance_pu2"], 1.7 * s_y ** 2, rtol=1e-12)
    assert np.allclose(phys["noise_variance_pu2"], np.array([0.02, 0.07]) * s_y ** 2, rtol=1e-12)


def test_raw_equals_standardized_inputs_when_feature_scales_are_equal():
    """B vs C isolates only the per-feature reweighting: with equal feature SDs the internal problems coincide."""
    X, Y = _data(equal_input_scales=True)
    sd = X.to_numpy().std(axis=0)
    X = pd.DataFrame((X.to_numpy() - X.to_numpy().mean(axis=0)) / sd * 2e-3 + 1.02, columns=X.columns)
    b, c = _fit("B", X, Y), _fit("C", X, Y)
    np.testing.assert_allclose(c.model.train_x.numpy(), b.model.train_x.numpy(), rtol=0, atol=1e-10)
    assert math.isclose(c.log_marginal_likelihood_value_, b.log_marginal_likelihood_value_, rel_tol=1e-9)


def test_centred_equals_standardized_outputs_when_output_scales_are_equal():
    """B vs D isolates only the per-output prior amplitude."""
    X, Y = _data(equal_output_scales=True)
    b, d = _fit("B", X, Y), _fit("D", X, Y)
    np.testing.assert_allclose(d.model.train_y.numpy(), b.model.train_y.numpy(), rtol=0, atol=1e-10)
    for a, e in zip(b.predict(X), d.predict(X)):
        np.testing.assert_allclose(a.to_numpy(), e.to_numpy(), rtol=1e-9, atol=1e-15)


def test_scaled_model_round_trip_and_shared_warm_start(tmp_path):
    X, Y = _data()
    shared = ScaledSharedGP(RAW, CENTER, verbose=False).fit(X, Y, theta=THETA[:3])
    model = ScaledPerOutputGP(RAW, CENTER, verbose=False).fit(X, Y, shared_model=shared, warm_start_source="test")
    path = tmp_path / "e.pth"
    model.save(path)
    loaded = PerOutputNoiseDSSEGaussianProcess.load(path)
    for a, b in zip(model.predict(X), loaded.predict(X)):
        assert np.array_equal(a.to_numpy(), b.to_numpy())
    with pytest.raises(ValueError):
        ScaledPerOutputGP(STANDARDIZE, CENTER, verbose=False).fit(X, Y, shared_model=shared)


def test_feature_diagnostics_noise_share_and_upweighting():
    rng = np.random.default_rng(1)
    clean = pd.DataFrame(rng.normal(size=(500, 2)) * [1.0, 3.0], columns=["bus_1_vm_pu", "bus_2_vm_pu"])
    noisy = clean + rng.normal(size=(500, 2))
    frame = feature_diagnostics(noisy, clean, list(clean.columns))
    assert np.allclose(frame["snr_variance_ratio"], [1.0, 9.0], rtol=0.25)
    # standardization upweights the noisier (lower-variance) feature
    assert frame.loc[0, "standardization_upweighting"] > 1 > frame.loc[1, "standardization_upweighting"]
    assert math.isclose(frame["distance_weight_raw"].sum(), 1.0)


def _brute_c(s, e):
    num = den = 0.0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if e[i] == e[j]:
                continue
            den += 1
            num += 0.5 if s[i] == s[j] else float((s[i] > s[j]) == (e[i] > e[j]))
    return num / den


def test_harrell_c_matches_brute_force_with_ties():
    rng = np.random.default_rng(2)
    for _ in range(4):
        s = rng.integers(0, 5, 60).astype(float)
        e = rng.integers(0, 6, 60) + 0.3 * s
        assert math.isclose(vev.harrell_c(s, e), _brute_c(s, e), rel_tol=1e-12)
    s = np.abs(rng.normal(size=200))
    assert math.isclose(vev.harrell_c(s, s ** 2), 1.0)  # same ordering
    assert math.isclose(vev.harrell_c(s, 1.0 / s), 0.0)  # reversed ordering
    assert vev.harrell_c(np.ones(50), rng.normal(size=50)) == 0.5


def test_cross_bus_c_matches_brute_force():
    rng = np.random.default_rng(3)
    sd, e = rng.normal(size=(6, 7)), rng.normal(size=(6, 7))
    sd[0, :2] = 1.0
    np.testing.assert_allclose(vev.cross_bus_c(sd, e), [_brute_c(sd[t], e[t]) for t in range(6)], rtol=1e-12)


# ---------------------------------------------------------------------------
# Exported results
# ---------------------------------------------------------------------------

needs_results = pytest.mark.skipif(not (OUT / "frozen_record.json").exists(), reason="results not generated")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@needs_results
def test_frozen_record_protocol_and_checkpoints():
    frozen = json.loads((OUT / "frozen_record.json").read_text())
    assert frozen["protocol_sha256"] == _sha(experiment_root() / "PROTOCOL.md")
    for parts in frozen["checkpoints"].values():
        for info in parts.values():
            assert _sha(OUT / info["file"]) == info["sha256"]
    for info in list(frozen["model_a"]["checkpoints"].values()) + list(frozen["model_a"]["extracted_predictions"].values()):
        assert _sha(OUT / info["file"]) == info["sha256"]
    for name in TRAINED_MODELS:
        c = frozen["checks"][name]
        assert c["scaling"]["passed"] and c["literal_pu_equivalence"]["passed"] and c["checkpoint_reload"]["passed"]
    assert not any(frozen["restart_flags"].values())


@needs_results
def test_hyperparameters_physical_units_and_bounds():
    hyper = pd.read_csv(OUT / "models" / "hyperparameters.csv").set_index("model")
    scales = json.loads((OUT / "preprocessing" / "scales.json").read_text())
    for name in ("C", "E"):
        assert math.isclose(hyper.loc[name, "length_scale_pu"], hyper.loc[name, "length_scale"] * scales["S_x_pu"],
                            rel_tol=1e-9)
    per_bus = pd.read_csv(OUT / "models" / "per_bus_training.csv")
    for name in ("D", "E"):
        f = per_bus[per_bus["model"] == name]
        assert np.allclose(f["signal_variance_pu2"], hyper.loc[name, "constant_value"] * scales["S_y_pu"] ** 2)
    jac = hyper["log_marginal_likelihood_pu"] - hyper["log_marginal_likelihood_internal"]
    assert np.allclose(jac, hyper["lml_jacobian_pu"])
    assert math.isclose(jac["A"], jac["B"]) and math.isclose(jac["B"], jac["C"]) and math.isclose(jac["D"], jac["E"])


@needs_results
@pytest.mark.parametrize("day_set", ["calibration", "test"])
def test_metrics_cover_five_models(day_set):
    folder = OUT / "metrics" / f"{day_set}_days"
    if not folder.exists():
        pytest.skip("evaluation not run")
    pooled = pd.read_csv(folder / "pooled_metrics.csv")
    assert set(pooled["model"]) == set(MODELS)
    rank = pd.read_csv(folder / "ranking_summary.csv")
    assert rank["bus_median_temporal_c"].between(0, 1).all()
    boot = pd.read_csv(folder / "bootstrap_differences.csv")
    assert set(boot["comparison"]) == {"B-A", "C-B", "D-B", "E-C", "E-D"}
    for name in TRAINED_MODELS:
        with np.load(OUT / "predictions" / f"model_{name.lower()}_{day_set}.npz") as data:
            assert np.allclose(data["var_latent"] + data["noise_variance"][None, :], data["var"], rtol=1e-9)
            assert (data["var"] > 0).all()


@needs_results
def test_report_summary_table():
    path = OUT / "REPORT.md"
    if not path.exists():
        pytest.skip("report not written")
    text = path.read_text()
    for model in MODELS:
        assert f"| {model} |" in text
    assert "Deviations" in text
