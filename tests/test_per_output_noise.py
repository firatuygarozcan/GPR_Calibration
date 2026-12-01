"""Ported GP model (unchanged mathematics), checked as in PhI-GPR ``tests/test_per_output_noise.py``.

1. tied noise  -> identical to the shared-kernel model;
2. fast (eigendecomposition) path == reference (per-output Cholesky) path;
3. analytic gradient == central finite differences;
4. warm-started fit and checkpoint round trip.
"""

import math

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from gpr_calibration.models.shared_kernel import GPyTorchDSSEGaussianProcess


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(3)
    n, d, t, nt = 240, 12, 7, 90
    X = rng.normal(size=(n + nt, d)) * rng.uniform(0.2, 4.0, size=d) + rng.normal(size=d)
    W = rng.normal(size=(d, t)) / 4
    Y = 1.0 + 0.02 * np.tanh(X @ W / 3) + 3e-4 * rng.normal(size=(n + nt, t))
    Y[:, 2] = 1.0
    cols = [f"bus_{i}_p_mw" for i in range(d)]
    ycols = [f"bus_{100 + i}_vm_pu" for i in range(t)]
    X_train = pd.DataFrame(X[:n], columns=cols)
    X_test = pd.DataFrame(X[n:], columns=cols, index=np.arange(n, n + nt))
    Y_train = pd.DataFrame(Y[:n], columns=ycols)
    shared = GPyTorchDSSEGaussianProcess(verbose=False).fit(X_train, Y_train)
    return X_train, Y_train, X_test, shared


def unequal_theta(shared, n_outputs, seed=11):
    rng = np.random.default_rng(seed)
    h = shared.hyperparameters()
    noise = 10.0 ** rng.uniform(-6, -1, size=n_outputs)
    return np.log(np.concatenate([[h["constant_value"], h["length_scale"]], noise]))


def test_tied_noise_matches_shared_model(problem):
    X_train, Y_train, X_test, shared = problem
    h = shared.hyperparameters()
    gp = PerOutputNoiseDSSEGaussianProcess(verbose=False).fit(X_train, Y_train, hyperparameters=h)
    relative = abs(gp.log_marginal_likelihood_value_ - shared.log_marginal_likelihood_value_)
    assert relative / abs(shared.log_marginal_likelihood_value_) <= 1e-9
    for X in (X_train, X_test):
        frame_s, std_s = shared.predict(X)
        frame_p, std_p = gp.predict(X)
        np.testing.assert_allclose(frame_p.to_numpy(), frame_s.to_numpy(), rtol=0, atol=1e-9)
        np.testing.assert_allclose(std_p.to_numpy(), std_s.to_numpy(), rtol=0, atol=1e-9)


def test_fast_path_matches_reference_path(problem):
    X_train, Y_train, X_test, shared = problem
    theta = unequal_theta(shared, Y_train.shape[1])
    gp = PerOutputNoiseDSSEGaussianProcess(verbose=False).fit(X_train, Y_train, theta=theta)
    assert math.isclose(gp.model.log_marginal_likelihood(), gp.model.reference_log_marginal_likelihood(), rel_tol=1e-10)
    for X in (X_train, X_test):
        x = gp.transform_inputs(X)
        mean, latent = gp.model.latent_moments(x)
        ref_mean, ref_latent, ref_predictive = gp.model.reference_moments(x)
        np.testing.assert_allclose(mean.numpy(), ref_mean.numpy(), rtol=0, atol=1e-8)
        np.testing.assert_allclose(latent.numpy(), ref_latent.numpy(), rtol=0, atol=1e-8)
        _, _, predictive = gp.predict_normalized(X)
        np.testing.assert_allclose(predictive, np.clip(ref_predictive.numpy(), 0, None), rtol=0, atol=1e-8)


def test_analytic_gradient_matches_finite_differences(problem):
    X_train, Y_train, _, shared = problem
    gp = PerOutputNoiseDSSEGaussianProcess(verbose=False).fit(
        X_train, Y_train, theta=unequal_theta(shared, Y_train.shape[1], seed=5))
    model = gp.model
    theta = model.theta()
    _, gradient = model.log_marginal_likelihood_and_gradient()
    numeric = np.empty_like(theta)
    for k in range(theta.size):
        shift = np.zeros_like(theta)
        shift[k] = 1e-5
        model.set_theta(theta + shift)
        plus = model.reference_log_marginal_likelihood()
        model.set_theta(theta - shift)
        minus = model.reference_log_marginal_likelihood()
        numeric[k] = (plus - minus) / 2e-5
    model.set_theta(theta)
    assert np.max(np.abs(gradient - numeric) / np.maximum(np.abs(numeric), 1.0)) < 1e-4


def test_warm_start_fit_and_checkpoint_round_trip(problem, tmp_path):
    X_train, Y_train, X_test, shared = problem
    gp = PerOutputNoiseDSSEGaussianProcess(verbose=False).fit(X_train, Y_train, shared_model=shared,
                                                              warm_start_source="test")
    assert gp.warm_start["constant_value"] == shared.hyperparameters()["constant_value"]
    assert gp.log_marginal_likelihood_value_ >= gp.optimizer_result["log_marginal_likelihood_at_warm_start"] - 1e-9
    path = tmp_path / "model.pth"
    gp.save(path)
    loaded = PerOutputNoiseDSSEGaussianProcess.load(path)
    mean, std = gp.predict(X_test)
    mean_l, std_l = loaded.predict(X_test)
    np.testing.assert_array_equal(mean.to_numpy(), mean_l.to_numpy())
    np.testing.assert_array_equal(std.to_numpy(), std_l.to_numpy())
