"""GP1 (voltage), GP2 (held-out squared residuals), positivity safeguard and predictions.

Both GPs are instances of the repository's per-output-noise GP
(``models.per_output_noise``), fitted with the unchanged procedure of
``pipeline.fit_gp``: a shared-kernel GP first, then the per-output-noise GP
warm-started from it. Moments are converted to physical units with the
model's own output normalization (``v_phys = v_normalized * s_i**2``).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd

from ..config import TEST_BATCH_DAYS
from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..models.shared_kernel import GPyTorchDSSEGaussianProcess
from ..pipeline import fit_gp
from .config import GP2_KERNEL_SPEC, GP2_TARGET_LABEL, QUANTITY, RESIDUAL_COLUMN_SUFFIX, VARIANCE_FLOOR_W_MIN

GP1_TAG = "gp1_15days"
MODEL_A_TAG = "modelA_30days"
GP2_PREFIX = "gp2_residual"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def voltage_checkpoint_paths(checkpoint_dir, tag):
    return {"shared": checkpoint_dir / f"voltage_{tag}_shared.pth",
            "per_output": checkpoint_dir / f"voltage_{tag}_per_output.pth"}


def gp2_checkpoint_paths(checkpoint_dir):
    return {"shared": checkpoint_dir / f"{GP2_PREFIX}_shared.pth",
            "per_output": checkpoint_dir / f"{GP2_PREFIX}_per_output.pth"}


def fit_voltage_gp(X, Y, checkpoint_dir, tag):
    """Unchanged repository procedure (``pipeline.fit_gp``) for |V|; returns model and wall-clock seconds."""
    start = time.perf_counter()
    model, shared, seconds = fit_gp(X, Y, QUANTITY, checkpoint_dir, tag)
    seconds = dict(seconds)
    seconds["total_fit_seconds"] = time.perf_counter() - start
    return model, shared, seconds


def residual_frame(y, mean, index, target_columns):
    """``z_it = (y_it - mu1_it)^2`` with GP1's bus order."""
    z = (np.asarray(y, float) - np.asarray(mean, float)) ** 2
    return pd.DataFrame(z, index=index, columns=[c + RESIDUAL_COLUMN_SUFFIX for c in target_columns])


def fit_residual_gp(X, Z, checkpoint_dir):
    """GP2: same architecture and procedure as GP1, own hyperparameters, own scalers, fitted on ``Z``."""
    start = time.perf_counter()
    shared = GPyTorchDSSEGaussianProcess(kernel_spec=GP2_KERNEL_SPEC, target_label=GP2_TARGET_LABEL,
                                         verbose=False).fit(X, Z)
    shared_seconds = time.perf_counter() - start
    start_po = time.perf_counter()
    model = PerOutputNoiseDSSEGaussianProcess(kernel_spec=GP2_KERNEL_SPEC, target_label=GP2_TARGET_LABEL,
                                              verbose=False).fit(
        X, Z, shared_model=shared, warm_start_source=f"shared_model_fitted_in_pipeline:{GP2_PREFIX}")
    per_output_seconds = time.perf_counter() - start_po
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paths = gp2_checkpoint_paths(checkpoint_dir)
    shared.save(paths["shared"])
    model.save(paths["per_output"])
    return model, shared, {"shared_fit_seconds": shared_seconds, "per_output_fit_seconds": per_output_seconds,
                           "total_fit_seconds": time.perf_counter() - start}


def _batches(meta, batch_days=TEST_BATCH_DAYS):
    days = meta["day"].astype(int).to_numpy()
    unique = list(dict.fromkeys(days.tolist()))
    for start in range(0, len(unique), batch_days):
        yield np.isin(days, unique[start:start + batch_days])


def predict_moments(model, X, meta):
    """Predictive mean, latent and predictive (= original GPR) variance in physical units, 7-day batches.

    The predictive variance is exactly the square of ``model.predict``'s standard deviation.
    """
    s = np.asarray(model.y_train_std_, float)
    ybar = np.asarray(model.y_train_mean_, float)
    means, latents, predictives = [], [], []
    for rows in _batches(meta):
        mean_n, latent_n, predictive_n = model.predict_normalized(X.loc[rows])
        means.append(s[None, :] * mean_n + ybar[None, :])
        latents.append(latent_n * s[None, :] ** 2)
        predictives.append(predictive_n * s[None, :] ** 2)
    out = {"mean": np.vstack(means), "v_lat": np.vstack(latents), "v_pred": np.vstack(predictives),
           "w": np.asarray(model.noise_levels(), float) * s ** 2}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise RuntimeError("Non-finite GP moments.")
    return out


def predict_mean(model, X, meta):
    """Posterior mean only (physical units), 7-day batches."""
    s = np.asarray(model.y_train_std_, float)
    ybar = np.asarray(model.y_train_mean_, float)
    parts = []
    for rows in _batches(meta):
        mean_n, _, _ = model.predict_normalized(X.loc[rows])
        parts.append(s[None, :] * mean_n + ybar[None, :])
    mean = np.vstack(parts)
    if not np.isfinite(mean).all():
        raise RuntimeError("Non-finite GP2 mean.")
    return mean


def check_predict_consistency(model, X, meta, moments, n_rows=96):
    """``v_pred`` equals ``model.predict``'s std^2 on the first day (guards the unit conversion)."""
    rows = np.zeros(len(X), dtype=bool)
    rows[:n_rows] = True
    mean, std = model.predict(X.loc[rows])
    dm = float(np.max(np.abs(mean.to_numpy(float) - moments["mean"][rows])))
    dv = float(np.max(np.abs(std.to_numpy(float) ** 2 - moments["v_pred"][rows]) / moments["v_pred"][rows]))
    if dm > 1e-12 or dv > 1e-9:
        raise RuntimeError(f"Moments differ from model.predict (mean {dm:.2e}, rel. var {dv:.2e}).")
    return {"max_abs_mean_difference": dm, "max_rel_variance_difference": dv}


def variance_floor(gp1):
    """``v_floor_i = w_min * s1_i^2`` (smallest predictive variance GP1's parameterization can express)."""
    return VARIANCE_FLOOR_W_MIN * np.asarray(gp1.y_train_std_, float) ** 2


def safeguarded_variance(m2, floor):
    m2 = np.asarray(m2, float)
    floor = np.broadcast_to(np.asarray(floor, float), m2.shape)
    active = m2 < floor
    variance = np.where(active, floor, m2)
    if not (np.isfinite(variance).all() and (variance > 0).all()):
        raise RuntimeError("Safeguarded variance is not finite and strictly positive.")
    return variance, active


def floor_summary(m2, floor, name):
    m2 = np.asarray(m2, float)
    active = m2 < np.broadcast_to(floor, m2.shape)
    return {"dataset": name, "n_predictions": int(m2.size), "n_non_positive": int((m2 <= 0).sum()),
            "n_floor_active": int(active.sum()), "fraction_floor_active": float(active.mean()),
            "n_buses_with_floor_active": int(active.any(axis=0).sum()),
            "min_m2": float(m2.min()), "min_m2_over_floor": float((m2 / floor[None, :]).min())}
