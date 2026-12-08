"""Constrained fit (the repository's two-stage procedure with the bounded KernelSpec) and training diagnostics."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..models.shared_kernel import LOG_2PI, GPyTorchDSSEGaussianProcess
from .config import BOUND_RTOL, CONSTRAINED_KERNEL_SPEC, CONSTRAINED_TAG, TARGET_LABEL


def checkpoint_paths(checkpoint_dir, tag=CONSTRAINED_TAG):
    return {"shared": checkpoint_dir / f"voltage_{tag}_shared.pth",
            "per_output": checkpoint_dir / f"voltage_{tag}_per_output.pth"}


def fit_constrained(X, Y, checkpoint_dir, spec=CONSTRAINED_KERNEL_SPEC, tag=CONSTRAINED_TAG):
    """``pipeline.fit_gp`` with ``spec``: shared-noise fit from the spec's start, then the per-output fit warm-started
    from it. Both stages use the same ``spec`` (and therefore the same length-scale bounds)."""
    start = time.perf_counter()
    shared = GPyTorchDSSEGaussianProcess(kernel_spec=spec, target_label=TARGET_LABEL, verbose=False).fit(X, Y)
    shared_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model = PerOutputNoiseDSSEGaussianProcess(kernel_spec=spec, target_label=TARGET_LABEL, verbose=False).fit(
        X, Y, shared_model=shared, warm_start_source=f"shared_model_fitted_in_experiment:{tag}")
    per_output_seconds = time.perf_counter() - start
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paths = checkpoint_paths(checkpoint_dir, tag)
    shared.save(paths["shared"])
    model.save(paths["per_output"])
    return model, shared, {"shared_fit_seconds": shared_seconds, "per_output_fit_seconds": per_output_seconds}


def _at(value, bounds, rtol=BOUND_RTOL):
    low, high = bounds
    return {"at_lower": bool(abs(value - low) <= rtol * abs(low)), "at_upper": bool(abs(value - high) <= rtol * abs(high))}


def shared_stage(shared):
    """Hyperparameters, LML and dLML/dtheta (theta = [log c, log l, log w]) of a fitted shared-noise GP."""
    m = shared.model
    m.train()
    m.likelihood.train()
    parameters = m._raw_parameters()
    for p in parameters:
        p.grad = None
    lml = m.exact_marginal_log_likelihood()
    lml.backward()
    grad = [float(p.grad.reshape(-1)[0]) for p in parameters]
    m.eval()
    m.likelihood.eval()
    h = shared.hyperparameters()
    spec = shared.kernel_spec
    return {"constant_value": h["constant_value"], "length_scale": h["length_scale"], "noise_level": h["noise_level"],
            "log_marginal_likelihood": float(lml.detach()),
            "dlml_dlog_constant_value": grad[0], "dlml_dlog_length_scale": grad[1], "dlml_dlog_noise_level": grad[2],
            "length_scale_bounds": list(spec.length_scale_bounds),
            **{f"length_scale_{k}": v for k, v in _at(h["length_scale"], spec.length_scale_bounds).items()},
            **{f"constant_value_{k}": v for k, v in _at(h["constant_value"], spec.constant_value_bounds).items()},
            **{f"noise_level_{k}": v for k, v in _at(h["noise_level"], spec.noise_level_bounds).items()},
            "optimizer": shared.optimizer_result}


def lml_terms(model):
    """Per-output LML of the per-output-noise GP split into data fit, complexity and constant (normalized targets),
    plus the effective degrees of freedom tr(K_f K_i^-1) = sum_j lam_j / (lam_j + w_i + alpha)."""
    gp = model.model
    with torch.no_grad():
        lam, _, noise, rotated, d, _ = gp._fast_terms(gp.signal_covariance())
        n = rotated.shape[0]
        data_fit = (-0.5 * (rotated * rotated / d).sum(dim=0)).numpy()
        complexity = (-0.5 * torch.log(d).sum(dim=0)).numpy()
        dof = (lam[:, None] / d).sum(dim=0).numpy()
    constant = np.full(data_fit.shape, -0.5 * n * LOG_2PI)
    return {"data_fit": data_fit, "complexity": complexity, "constant": constant,
            "lml": data_fit + complexity + constant, "effective_dof": dof, "n_train": int(n),
            "eigenvalues": lam.numpy()}


def per_output_diagnostics(model, name, bus_order, measured):
    """Summary dict and per-bus table of a fitted per-output-noise GP."""
    gp = model.model
    lml, grad = gp.log_marginal_likelihood_and_gradient()
    terms = lml_terms(model)
    if not math.isclose(float(terms["lml"].sum()), lml, rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError(f"{name}: LML decomposition {terms['lml'].sum()} != {lml}.")
    if not math.isclose(lml, float(model.log_marginal_likelihood_value_), rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError(f"{name}: LML {lml} differs from the stored value {model.log_marginal_likelihood_value_}.")
    h = gp.hyperparameters()
    spec = model.kernel_spec
    w = np.asarray(h["noise_levels"], float)
    s = np.asarray(model.y_train_std_, float)
    lam = terms["eigenvalues"]
    summary = {
        "model": name, "constant_value": h["constant_value"], "length_scale": h["length_scale"],
        "noise_level_median": float(np.median(w)), "noise_level_min": float(w.min()), "noise_level_max": float(w.max()),
        "length_scale_bounds": list(spec.length_scale_bounds),
        **{f"length_scale_{k}": v for k, v in _at(h["length_scale"], spec.length_scale_bounds).items()},
        **{f"constant_value_{k}": v for k, v in _at(h["constant_value"], spec.constant_value_bounds).items()},
        "n_noise_at_lower": int(sum(_at(v, spec.noise_level_bounds)["at_lower"] for v in w)),
        "n_noise_at_upper": int(sum(_at(v, spec.noise_level_bounds)["at_upper"] for v in w)),
        "dlml_dlog_constant_value": float(grad[0]), "dlml_dlog_length_scale": float(grad[1]),
        "max_abs_dlml_dlog_noise": float(np.abs(grad[2:]).max()),
        "log_marginal_likelihood": float(lml), "lml_data_fit": float(terms["data_fit"].sum()),
        "lml_complexity": float(terms["complexity"].sum()), "lml_constant": float(terms["constant"].sum()),
        "effective_dof_median": float(np.median(terms["effective_dof"])),
        "effective_dof_min": float(terms["effective_dof"].min()), "effective_dof_max": float(terms["effective_dof"].max()),
        "n_train": terms["n_train"], "n_outputs": int(len(w)),
        "signal_eigenvalues_above_median_noise": int((lam > np.median(w)).sum()),
        "signal_eigenvalue_share_top10": float(np.sort(lam)[::-1][:10].sum() / lam.sum()),
        "optimizer": model.optimizer_result, "warm_start": model.warm_start,
    }
    table = pd.DataFrame({
        "model": name, "bus": bus_order, "measured_flag": [b in set(measured) for b in bus_order],
        "noise_level": w, "noise_variance_pu2": w * s ** 2, "y_train_std_pu": s,
        "signal_variance_pu2": h["constant_value"] * s ** 2,
        "noise_share_of_prior_variance": w / (h["constant_value"] + w),
        "lml": terms["lml"], "lml_data_fit": terms["data_fit"], "lml_complexity": terms["complexity"],
        "effective_dof": terms["effective_dof"], "dlml_dlog_noise": np.asarray(grad[2:], float),
    })
    return summary, table


def identical_training_data(model_b, model_l):
    """L18 and B must see the same scaled inputs, normalized targets, scaler and normalization."""
    checks = {
        "train_x_bit_identical": bool(np.array_equal(model_b.model.train_x.numpy(), model_l.model.train_x.numpy())),
        "train_y_bit_identical": bool(np.array_equal(model_b.model.train_y.numpy(), model_l.model.train_y.numpy())),
        "scaler_mean_identical": bool(np.array_equal(model_b.scaler.mean_, model_l.scaler.mean_)),
        "scaler_scale_identical": bool(np.array_equal(model_b.scaler.scale_, model_l.scaler.scale_)),
        "y_train_mean_identical": bool(np.array_equal(model_b.y_train_mean_, model_l.y_train_mean_)),
        "y_train_std_identical": bool(np.array_equal(model_b.y_train_std_, model_l.y_train_std_)),
        "input_columns_identical": list(model_b.input_columns) == list(model_l.input_columns),
        "target_columns_identical": list(model_b.target_columns) == list(model_l.target_columns),
        "alpha_identical": float(model_b.alpha) == float(model_l.alpha),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Training data of B and L18 differ: {checks}")
    return checks
