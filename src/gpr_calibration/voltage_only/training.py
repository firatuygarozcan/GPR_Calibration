"""Fits of B-E (the repository's two-stage procedure with a scaling mode) and the training diagnostics and checks of
PROTOCOL.md sections 5 and 6."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.preprocessing import StandardScaler

from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..models.shared_kernel import LOG_2PI
from .config import BOUND_RTOL, CENTER, CONFIGURATIONS, KERNEL_SPEC, RAW, STANDARDIZE, TARGET_LABEL
from .preprocessing import ScaledPerOutputGP, ScaledSharedGP, common_scale, output_scale, physical_hyperparameters


def checkpoint_paths(checkpoint_dir, name):
    return {"shared": checkpoint_dir / f"voltage_only_{name}_shared.pth",
            "per_output": checkpoint_dir / f"voltage_only_{name}_per_output.pth"}


def modes(name):
    config = CONFIGURATIONS[name]
    return config["input_scaling"], config["output_scaling"]


def fit_model(name, X, Y, checkpoint_dir=None, spec=KERNEL_SPEC):
    """``pipeline.fit_gp`` with the model's scaling mode in both stages: shared-noise fit from the spec's start,
    then the per-output fit warm-started from it."""
    input_scaling, output_scaling = modes(name)
    start = time.perf_counter()
    shared = ScaledSharedGP(input_scaling, output_scaling, kernel_spec=spec, target_label=TARGET_LABEL,
                            verbose=False).fit(X, Y)
    shared_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model = ScaledPerOutputGP(input_scaling, output_scaling, kernel_spec=spec, target_label=TARGET_LABEL,
                              verbose=False).fit(X, Y, shared_model=shared,
                                                 warm_start_source=f"shared_model_fitted_in_experiment:{name}")
    per_output_seconds = time.perf_counter() - start
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        paths = checkpoint_paths(checkpoint_dir, name)
        shared.save(paths["shared"])
        model.save(paths["per_output"])
    return model, shared, {"shared_fit_seconds": shared_seconds, "per_output_fit_seconds": per_output_seconds}


# ---------------------------------------------------------------------------
# Bounds, shared stage, LML terms
# ---------------------------------------------------------------------------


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
            "log_marginal_likelihood_internal": float(lml.detach()),
            "dlml_dlog_constant_value": grad[0], "dlml_dlog_length_scale": grad[1], "dlml_dlog_noise_level": grad[2],
            **{f"length_scale_{k}": v for k, v in _at(h["length_scale"], spec.length_scale_bounds).items()},
            **{f"constant_value_{k}": v for k, v in _at(h["constant_value"], spec.constant_value_bounds).items()},
            **{f"noise_level_{k}": v for k, v in _at(h["noise_level"], spec.noise_level_bounds).items()},
            "optimizer": shared.optimizer_result}


def lml_terms(model):
    """Per-output LML (internal units) split into data fit, complexity and constant, and the effective degrees of
    freedom tr(K_f K_i^-1) = sum_j lam_j / (lam_j + w_i + alpha)."""
    gp = model.model
    with torch.no_grad():
        lam, _, _, rotated, d, _ = gp._fast_terms(gp.signal_covariance())
        n = rotated.shape[0]
        data_fit = (-0.5 * (rotated * rotated / d).sum(dim=0)).numpy()
        complexity = (-0.5 * torch.log(d).sum(dim=0)).numpy()
        dof = (lam[:, None] / d).sum(dim=0).numpy()
    constant = np.full(data_fit.shape, -0.5 * n * LOG_2PI)
    return {"data_fit": data_fit, "complexity": complexity, "constant": constant,
            "lml": data_fit + complexity + constant, "effective_dof": dof, "n_train": int(n),
            "eigenvalues": lam.numpy()}


def distance_ratios(model):
    """Length scale relative to the pairwise and nearest-neighbour distances of the training rows, in the model's own
    internal input space (invariant to the common reparameterization)."""
    u = model.model.train_x.numpy()
    d = pdist(u)
    full = squareform(d)
    np.fill_diagonal(full, np.inf)
    nn = full.min(axis=1)
    ell = float(model.model.hyperparameters()["length_scale"])
    med, rms, nn_med = float(np.median(d)), float(np.sqrt(np.mean(d * d))), float(np.median(nn))
    return {"length_scale_internal": ell, "median_pairwise_distance": med, "rms_pairwise_distance": rms,
            "median_nn_distance": nn_med, "length_scale_over_median_distance": ell / med,
            "length_scale_over_rms_distance": ell / rms, "length_scale_over_median_nn_distance": ell / nn_med,
            "rbf_correlation_at_median_distance": math.exp(-0.5 * (med / ell) ** 2),
            "rbf_correlation_at_median_nn_distance": math.exp(-0.5 * (nn_med / ell) ** 2),
            "rbf_correlation_at_p95_distance": math.exp(-0.5 * (float(np.quantile(d, 0.95)) / ell) ** 2)}


def per_output_diagnostics(model, name, bus_order, measured, input_scaling):
    """Summary dict and per-bus table of a fitted per-output-noise GP, internal and physical units."""
    gp = model.model
    lml, grad = gp.log_marginal_likelihood_and_gradient()
    terms = lml_terms(model)
    if not math.isclose(float(terms["lml"].sum()), lml, rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError(f"{name}: LML decomposition {terms['lml'].sum()} != {lml}.")
    if not math.isclose(lml, float(model.log_marginal_likelihood_value_), rel_tol=1e-9, abs_tol=1e-6):
        raise RuntimeError(f"{name}: LML {lml} differs from the stored value {model.log_marginal_likelihood_value_}.")
    h = gp.hyperparameters()
    spec = model.kernel_spec
    phys = physical_hyperparameters(model, input_scaling)
    w = np.asarray(h["noise_levels"], float)
    kappa = np.asarray(model.y_train_std_, float)
    n = terms["n_train"]
    jacobian_i = -n * np.log(kappa)
    lam = terms["eigenvalues"]
    log_ell = math.log(h["length_scale"])
    low, high = (math.log(b) for b in spec.length_scale_bounds)
    c = h["constant_value"]
    summary = {
        "model": name, "input_scaling": CONFIGURATIONS[name]["input_scaling"],
        "output_scaling": CONFIGURATIONS[name]["output_scaling"], "inputs": CONFIGURATIONS[name]["inputs"],
        "n_inputs": int(gp.train_x.shape[1]), "n_train": n, "n_outputs": int(len(w)),
        "constant_value": c, "length_scale": h["length_scale"],
        "length_scale_pu": phys["length_scale_pu"] if phys["length_scale_pu"] is not None else np.nan,
        "noise_level_median": float(np.median(w)), "noise_level_min": float(w.min()), "noise_level_max": float(w.max()),
        "noise_to_signal_median": float(np.median(w / c)), "noise_to_signal_min": float((w / c).min()),
        "noise_to_signal_max": float((w / c).max()),
        "signal_variance_pu2_median": float(np.median(phys["signal_variance_pu2"])),
        "signal_variance_pu2_min": float(phys["signal_variance_pu2"].min()),
        "signal_variance_pu2_max": float(phys["signal_variance_pu2"].max()),
        "noise_variance_pu2_median": float(np.median(phys["noise_variance_pu2"])),
        "noise_variance_pu2_min": float(phys["noise_variance_pu2"].min()),
        "noise_variance_pu2_max": float(phys["noise_variance_pu2"].max()),
        "log_length_scale_above_lower_bound": log_ell - low, "log_length_scale_below_upper_bound": high - log_ell,
        **{f"length_scale_{k}": v for k, v in _at(h["length_scale"], spec.length_scale_bounds).items()},
        **{f"constant_value_{k}": v for k, v in _at(c, spec.constant_value_bounds).items()},
        "n_noise_at_lower": int(sum(_at(v, spec.noise_level_bounds)["at_lower"] for v in w)),
        "n_noise_at_upper": int(sum(_at(v, spec.noise_level_bounds)["at_upper"] for v in w)),
        "dlml_dlog_constant_value": float(grad[0]), "dlml_dlog_length_scale": float(grad[1]),
        "max_abs_dlml_dlog_noise": float(np.abs(grad[2:]).max()), "max_abs_gradient": float(np.abs(grad).max()),
        "log_marginal_likelihood_internal": float(lml),
        "lml_jacobian_pu": float(jacobian_i.sum()), "log_marginal_likelihood_pu": float(lml + jacobian_i.sum()),
        "lml_data_fit": float(terms["data_fit"].sum()), "lml_complexity_internal": float(terms["complexity"].sum()),
        "lml_constant": float(terms["constant"].sum()),
        "effective_dof_median": float(np.median(terms["effective_dof"])),
        "effective_dof_min": float(terms["effective_dof"].min()), "effective_dof_max": float(terms["effective_dof"].max()),
        "signal_eigenvalues_above_median_noise": int((lam > np.median(w)).sum()),
        "signal_eigenvalue_share_top10": float(np.sort(lam)[::-1][:10].sum() / lam.sum()),
        **distance_ratios(model),
        "optimizer": model.optimizer_result, "warm_start": model.warm_start,
    }
    summary["length_scale_internal"] = h["length_scale"]
    table = pd.DataFrame({
        "model": name, "bus": bus_order, "measured_flag": [b in set(measured) for b in bus_order],
        "output_scale_pu": kappa, "noise_level": w, "noise_to_signal": w / c,
        "signal_variance_pu2": phys["signal_variance_pu2"], "noise_variance_pu2": phys["noise_variance_pu2"],
        "noise_share_of_prior_variance": w / (c + w),
        "lml_internal": terms["lml"], "lml_pu": terms["lml"] + jacobian_i, "lml_data_fit": terms["data_fit"],
        "lml_complexity_internal": terms["complexity"], "effective_dof": terms["effective_dof"],
        "dlml_dlog_noise": np.asarray(grad[2:], float),
    })
    return summary, table


# ---------------------------------------------------------------------------
# Checks (PROTOCOL.md section 5)
# ---------------------------------------------------------------------------


def scaling_checks(model, shared, X, Y, name, scales):
    input_scaling, output_scaling = modes(name)
    x = X.to_numpy(float)
    y = Y.to_numpy(float)
    train_x = model.model.train_x.numpy()
    train_y = model.model.train_y.numpy()
    checks = {"input_scaling": input_scaling, "output_scaling": output_scaling,
              "input_columns": list(model.input_columns) == list(X.columns),
              "target_columns": list(model.target_columns) == list(Y.columns)}
    if input_scaling == STANDARDIZE:
        checks["inputs_bit_identical_to_standard_scaler"] = bool(np.array_equal(train_x, StandardScaler().fit_transform(X)))
    else:
        S_x = common_scale(x.var(axis=0))
        checks["S_x"] = float(model.scaler.scale_[0])
        checks["S_x_matches_diagnostics_rel"] = abs(checks["S_x"] / scales["S_x_pu"] - 1.0)
        checks["inputs_equal_centred_over_S_x_max_abs"] = float(np.abs(train_x - (x - x.mean(axis=0)) / S_x).max())
        checks["inputs_raw_ok"] = bool(np.all(model.scaler.scale_ == model.scaler.scale_[0])
                                       and checks["S_x_matches_diagnostics_rel"] <= 1e-12
                                       and checks["inputs_equal_centred_over_S_x_max_abs"] <= 1e-12)
    std = output_scale(y)
    if output_scaling == STANDARDIZE:
        checks["targets_bit_identical_to_per_output_normalization"] = bool(
            np.array_equal(train_y, (y - y.mean(axis=0)) / std))
    else:
        S_y = common_scale(std ** 2)
        checks["S_y"] = float(model.y_train_std_[0])
        checks["S_y_matches_diagnostics_rel"] = abs(checks["S_y"] / scales["S_y_pu"] - 1.0)
        checks["targets_equal_centred_over_S_y_max_abs"] = float(np.abs(train_y - (y - y.mean(axis=0)) / S_y).max())
        checks["targets_centred_ok"] = bool(np.all(model.y_train_std_ == model.y_train_std_[0])
                                            and checks["S_y_matches_diagnostics_rel"] <= 1e-12
                                            and checks["targets_equal_centred_over_S_y_max_abs"] <= 1e-12)
    checks["shared_and_per_output_same_inputs"] = bool(
        np.array_equal(shared.model.train_inputs[0].numpy(), train_x))
    checks["shared_and_per_output_same_targets"] = bool(np.array_equal(shared.model.train_targets.T.numpy(), train_y))
    checks["shared_and_per_output_same_scalers"] = bool(
        np.array_equal(shared.scaler.scale_, model.scaler.scale_) and np.array_equal(shared.scaler.mean_, model.scaler.mean_)
        and np.array_equal(shared.y_train_std_, model.y_train_std_)
        and np.array_equal(shared.y_train_mean_, model.y_train_mean_))
    checks["kernel_spec_internal_default"] = bool(model.kernel_spec == KERNEL_SPEC == shared.kernel_spec)
    checks["alpha_internal"] = float(model.alpha)
    flags = [v for k, v in checks.items() if isinstance(v, bool)]
    checks["passed"] = bool(all(flags))
    if not checks["passed"]:
        raise RuntimeError(f"{name}: scaling checks failed: {checks}")
    return checks


def literal_pu_check(model, X, Y, name, query_rows=96):
    """Independent NumPy/SciPy computation on the p.u. arrays (raw, uncentred inputs; centred p.u. targets) with
    the hyperparameters in physical units."""
    input_scaling, _ = modes(name)
    x = X.to_numpy(float)
    yc = Y.to_numpy(float) - np.asarray(model.y_train_mean_, float)
    n, T = yc.shape
    phys = physical_hyperparameters(model, input_scaling)
    ell_d = np.asarray(phys["length_scale_pu_per_feature"], float)
    R = np.exp(-0.5 * cdist(x / ell_d, x / ell_d, "sqeuclidean"))
    c = phys["constant_value_internal"]
    with torch.no_grad():
        Kf = model.model.signal_covariance().numpy()
    kernel_diff = float(np.abs(c * R - Kf).max() / c)
    q = x[:query_rows]
    Rq = np.exp(-0.5 * cdist(q / ell_d, x / ell_d, "sqeuclidean"))
    mean_ref, std_ref = model.predict(X.iloc[:query_rows])
    mean_ref, var_ref = mean_ref.to_numpy(float), std_ref.to_numpy(float) ** 2
    lml_pu = np.empty(T)
    dmean, dvar = 0.0, 0.0
    for i in range(T):
        c_i, w_i, a_i = phys["signal_variance_pu2"][i], phys["noise_variance_pu2"][i], phys["alpha_pu2"][i]
        K = c_i * R
        K[np.diag_indices(n)] += w_i + a_i
        L = cholesky(K, lower=True)
        a = cho_solve((L, True), yc[:, i])
        lml_pu[i] = -0.5 * yc[:, i] @ a - np.log(np.diag(L)).sum() - 0.5 * n * LOG_2PI
        mean = model.y_train_mean_[i] + c_i * (Rq @ a)
        V = solve_triangular(L, (c_i * Rq).T, lower=True)
        var = c_i - (V * V).sum(axis=0) + w_i
        dmean = max(dmean, float(np.abs(mean - mean_ref[:, i]).max()))
        dvar = max(dvar, float(np.max(np.abs(var - var_ref[:, i]) / var_ref[:, i])))
    kappa = np.asarray(model.y_train_std_, float)
    expected = float(model.log_marginal_likelihood_value_) - n * np.log(kappa).sum()
    lml_rel = abs(lml_pu.sum() - expected) / abs(expected)
    out = {"kernel_max_abs_diff_over_c": kernel_diff, "lml_pu_literal": float(lml_pu.sum()),
           "lml_pu_from_internal": expected, "lml_rel_diff": float(lml_rel),
           "prediction_rows": int(query_rows), "mean_max_abs_diff_pu": dmean, "variance_max_rel_diff": dvar}
    out["passed"] = bool(kernel_diff <= 1e-12 and lml_rel <= 1e-9 and dmean <= 1e-9 and dvar <= 1e-6)
    # Translation invariance of the raw-input kernel (centred versus uncentred raw inputs).
    xm = x - x.mean(axis=0)
    out["translation_max_abs_diff"] = float(np.abs(np.exp(-0.5 * cdist(xm / ell_d, xm / ell_d, "sqeuclidean")) - R).max())
    if not out["passed"]:
        raise RuntimeError(f"{name}: literal p.u. equivalence failed: {out}")
    return out


def jitter_check(model, X, factors):
    """Predictions on the training rows and LML at the fitted hyperparameters with alpha multiplied by factors."""
    gp = model.model
    s = np.asarray(model.y_train_std_, float)
    alpha = gp.alpha
    base_mean, _, base_var = model.predict_normalized(X)
    base_lml = gp.log_marginal_likelihood()
    rows = []
    try:
        for f in factors:
            gp.alpha = alpha * f
            gp._prediction_cache = None
            mean, _, var = model.predict_normalized(X)
            rows.append({"alpha_factor": f, "alpha_internal": alpha * f,
                         "max_rel_sd_change": float(np.max(np.abs(np.sqrt(var / base_var) - 1.0))),
                         "max_abs_mean_change_pu": float(np.max(np.abs(mean - base_mean) * s[None, :])),
                         "lml_change_internal": float(gp.log_marginal_likelihood() - base_lml)})
    finally:
        gp.alpha = alpha
        gp._prediction_cache = None
    for r in rows:
        r["negligible"] = bool(r["max_rel_sd_change"] <= 1e-3 and r["max_abs_mean_change_pu"] <= 1e-6)
    return rows


def restart_check(name, X, Y, model, length_scales):
    """Refit from other shared-stage starts (validation only; never selects a model)."""
    rows = []
    theta0 = model.model.theta()
    lml0 = float(model.log_marginal_likelihood_value_)
    for ell0 in length_scales:
        spec = replace(KERNEL_SPEC, length_scale=float(ell0))
        start = time.perf_counter()
        other, shared, _ = fit_model(name, X, Y, None, spec)
        theta = other.model.theta()
        rows.append({"model": name, "start_length_scale_internal": float(ell0),
                     "shared_length_scale": float(shared.hyperparameters()["length_scale"]),
                     "length_scale": float(np.exp(theta[1])), "constant_value": float(np.exp(theta[0])),
                     "delta_lml_internal": float(other.log_marginal_likelihood_value_) - lml0,
                     "abs_delta_log_length_scale": float(abs(theta[1] - theta0[1])),
                     "abs_delta_log_constant_value": float(abs(theta[0] - theta0[0])),
                     "max_abs_delta_log_noise": float(np.abs(theta[2:] - theta0[2:]).max()),
                     "optimizer_success": bool(other.optimizer_result["success"]),
                     "seconds": time.perf_counter() - start})
        rows[-1]["flag_local_optimum"] = bool(rows[-1]["delta_lml_internal"] > 1.0)
    return rows


def reload_check(model, path, X):
    reloaded = PerOutputNoiseDSSEGaussianProcess.load(path)
    m0, s0 = model.predict(X)
    m1, s1 = reloaded.predict(X)
    out = {"theta_identical": bool(np.array_equal(reloaded.model.theta(), model.model.theta())),
           "predictions_bit_identical": bool(np.array_equal(m0.to_numpy(), m1.to_numpy())
                                            and np.array_equal(s0.to_numpy(), s1.to_numpy())),
           "scaler_scale_identical": bool(np.array_equal(reloaded.scaler.scale_, model.scaler.scale_)),
           "y_train_std_identical": bool(np.array_equal(reloaded.y_train_std_, model.y_train_std_))}
    out["passed"] = all(out.values())
    if not out["passed"]:
        raise RuntimeError(f"Reloaded checkpoint {path.name} differs: {out}")
    return out


def local_restart_check(name, X, Y, model, factors):
    """Supplementary (deviation 1 of the report; decided after the pre-specified restarts stalled and before any
    evaluation): restart the per-output stage from the fitted theta with the length scale multiplied by
    ``factors`` (c and every w_i at their fitted values). Tests whether the optimum is locally unique; never
    selects a model."""
    input_scaling, output_scaling = modes(name)
    theta0 = model.model.theta()
    lml0 = float(model.log_marginal_likelihood_value_)
    rows = []
    for f in factors:
        other = ScaledPerOutputGP(input_scaling, output_scaling, kernel_spec=KERNEL_SPEC, target_label=TARGET_LABEL,
                                  verbose=False)
        other._prepare(X, Y)
        if not np.array_equal(other.model.train_x.numpy(), model.model.train_x.numpy()):
            raise RuntimeError(f"{name}: restart inputs differ from the fitted model's.")
        start = theta0.copy()
        start[1] += math.log(f)
        t = time.perf_counter()
        other._optimize(start)
        theta = other.model.theta()
        rows.append({"model": name, "length_scale_start_factor": float(f),
                     "lml_at_start_internal": float(other.optimizer_result["log_marginal_likelihood_at_warm_start"]),
                     "delta_lml_internal": float(other.model.log_marginal_likelihood()) - lml0,
                     "length_scale": float(np.exp(theta[1])),
                     "abs_delta_log_length_scale": float(abs(theta[1] - theta0[1])),
                     "abs_delta_log_constant_value": float(abs(theta[0] - theta0[0])),
                     "max_abs_delta_log_noise": float(np.abs(theta[2:] - theta0[2:]).max()),
                     "optimizer_success": bool(other.optimizer_result["success"]),
                     "n_iterations": int(other.optimizer_result["n_iterations"]),
                     "seconds": time.perf_counter() - t})
        rows[-1]["flag_local_optimum"] = bool(rows[-1]["delta_lml_internal"] > 1.0)
        rows[-1]["returned_to_optimum"] = bool(abs(rows[-1]["delta_lml_internal"]) <= 0.01
                                               and rows[-1]["abs_delta_log_length_scale"] <= 0.01)
    return rows
