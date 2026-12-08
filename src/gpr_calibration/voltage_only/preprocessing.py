"""Scaling modes as an exact reparameterization, the scaled GP wrappers and the training-only diagnostics.

Scaling modes
-------------
Inputs, ``standardize``: ``u_d = (x_d - m_d) / s_d`` (the repository's StandardScaler, population SD).
Inputs, ``raw``: the model is the RBF GP on the raw p.u. measurements. It is fitted through
``u_d = (x_d - m_d) / S_x`` with ONE training scalar ``S_x = sqrt(mean_d s_d^2)``. The RBF kernel depends on
``||x - x'|| / l`` only, so the shift ``m_d`` changes nothing and ``l_pu = S_x * l_internal``: the default start
(l = 1) and bounds ([1e-2, 1e3]) in internal units are the start ``S_x`` and bounds ``[1e-2 S_x, 1e3 S_x]`` p.u.
for the raw-input model. In log space, where L-BFGS-B works, this is a translation of the length-scale
coordinate by ``log S_x``.

Outputs, ``standardize``: ``y'_i = (y_i - ybar_i) / s_i``.
Outputs, ``center``: the model is the GP on mean-centred p.u. targets ``y_i - ybar_i``. It is fitted through
``y'_i = (y_i - ybar_i) / S_y`` with ONE training scalar ``S_y = sqrt(mean_i s_i^2)``: ``c_pu = S_y^2 c``,
``w_i,pu = S_y^2 w_i``, ``alpha_pu = S_y^2 alpha``, ``LML_pu = LML_internal - n T log S_y``.

Both mappings leave every output's relative weighting unchanged (one scalar for all features, one scalar for all
outputs), so they are the raw / mean-centred models with scale-adapted start values, bounds and jitter. The
equivalence is verified numerically against a literal p.u. implementation (``training.literal_pu_check``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess, PerOutputNoiseGP
from ..models.shared_kernel import GPyTorchDSSEGaussianProcess, SharedKernelGP, make_likelihood
from .config import CENTER, RAW, STANDARDIZE

INPUT_MODES = (STANDARDIZE, RAW)
OUTPUT_MODES = (STANDARDIZE, CENTER)


def common_scale(variances):
    """``sqrt(mean(variances))``: RMS of the per-feature (or per-output) standard deviations."""
    return float(np.sqrt(np.mean(np.asarray(variances, float))))


def voltage_columns(columns):
    """The noisy |V| measurement columns (13 measured buses), in input-column order."""
    return [c for c in columns if c.startswith("bus_") and c.endswith("_vm_pu")]


def output_scale(y):
    """Per-output population SD with the repository's zero rule (sklearn's ``_handle_zeros_in_scale``)."""
    std = np.std(np.asarray(y, float), axis=0)
    std[std < 10 * np.finfo(std.dtype).eps] = 1.0
    return std


def _check_modes(input_scaling, output_scaling):
    if input_scaling not in INPUT_MODES or output_scaling not in OUTPUT_MODES:
        raise ValueError(f"Unknown scaling modes {input_scaling!r}, {output_scaling!r}.")


def _scale_training(obj, X, Y):
    """Fit both scalers on the training rows; set the wrapper's attributes; return scaled inputs and targets."""
    if not isinstance(Y, pd.DataFrame):
        Y = pd.DataFrame(Y, index=X.index)
    if len(X) != len(Y):
        raise ValueError("X and Y must contain the same number of samples.")
    obj.target_columns = list(Y.columns)
    obj.input_columns = list(X.columns) if isinstance(X, pd.DataFrame) else None
    obj.scaler.fit(X)
    if obj.input_scaling == RAW:
        # scaler.var_ keeps the per-feature variances (documentation); transform uses mean_ and scale_ only.
        obj.scaler.scale_ = np.full_like(obj.scaler.scale_, common_scale(obj.scaler.var_))
    X_scaled = obj.scaler.transform(X)
    y = Y.to_numpy(float)
    obj.y_train_mean_ = np.mean(y, axis=0)
    std = output_scale(y)
    if obj.output_scaling == CENTER:
        std = np.full_like(std, common_scale(std ** 2))
    obj.y_train_std_ = std
    return X_scaled, (y - obj.y_train_mean_) / obj.y_train_std_


class ScaledSharedGP(GPyTorchDSSEGaussianProcess):
    """Shared-noise stage with a scaling mode; both modes ``standardize`` = the repository class exactly."""

    def __init__(self, input_scaling=STANDARDIZE, output_scaling=STANDARDIZE, **kwargs):
        _check_modes(input_scaling, output_scaling)
        super().__init__(**kwargs)
        self.input_scaling, self.output_scaling = input_scaling, output_scaling

    def _prepare(self, X, Y):
        if self.input_scaling == STANDARDIZE and self.output_scaling == STANDARDIZE:
            return super()._prepare(X, Y)
        X_scaled, y_normalized = _scale_training(self, X, Y)
        likelihood = make_likelihood(len(X_scaled), self.kernel_spec, self.alpha)
        self.model = SharedKernelGP(X_scaled, y_normalized, likelihood, self.kernel_spec)
        return X_scaled, y_normalized


class ScaledPerOutputGP(PerOutputNoiseDSSEGaussianProcess):
    """Per-output-noise stage with a scaling mode; both modes ``standardize`` = the repository class exactly."""

    def __init__(self, input_scaling=STANDARDIZE, output_scaling=STANDARDIZE, **kwargs):
        _check_modes(input_scaling, output_scaling)
        super().__init__(**kwargs)
        self.input_scaling, self.output_scaling = input_scaling, output_scaling

    def _prepare(self, X, Y):
        if self.input_scaling == STANDARDIZE and self.output_scaling == STANDARDIZE:
            return super()._prepare(X, Y)
        X_scaled, y_normalized = _scale_training(self, X, Y)
        self.model = PerOutputNoiseGP(X_scaled, y_normalized, self.kernel_spec, self.alpha)
        return X_scaled, y_normalized


def input_scale_factor(model, input_scaling):
    """p.u. per internal input unit: the common scalar S_x (raw) or None (per-feature s_d, standardized)."""
    return float(model.scaler.scale_[0]) if input_scaling == RAW else None


def physical_hyperparameters(model, input_scaling):
    """Learned hyperparameters in physical units (p.u., p.u.^2) for every output."""
    h = model.model.hyperparameters()
    s = np.asarray(model.y_train_std_, float)
    w = np.asarray(model.noise_levels(), float)
    out = {"constant_value_internal": h["constant_value"], "length_scale_internal": h["length_scale"],
           "signal_variance_pu2": h["constant_value"] * s ** 2, "noise_variance_pu2": w * s ** 2,
           "alpha_pu2": float(model.alpha) * s ** 2, "output_scale_pu": s}
    factor = input_scale_factor(model, input_scaling)
    out["length_scale_pu"] = h["length_scale"] * factor if factor is not None else None
    out["length_scale_pu_per_feature"] = h["length_scale"] * np.asarray(model.scaler.scale_, float)
    return out


# ---------------------------------------------------------------------------
# Training-only preprocessing diagnostics
# ---------------------------------------------------------------------------


def feature_diagnostics(X, X_clean, columns):
    """Per-feature SD of the noisy input, of the clean value and of the measurement noise, SNR, and the
    feature's share of the expected squared pairwise distance under raw and under standardized scaling."""
    noisy = X[columns].to_numpy(float)
    clean = X_clean[columns].to_numpy(float)
    noise = noisy - clean
    var_noisy = noisy.var(axis=0)
    var_clean = clean.var(axis=0)
    var_noise = noise.var(axis=0)
    D = len(columns)
    frame = pd.DataFrame({
        "column": columns,
        "bus": [int(c.split("_")[1]) for c in columns],
        "quantity": ["_".join(c.split("_")[2:]) for c in columns],
        "mean_noisy": noisy.mean(axis=0),
        "sd_noisy": np.sqrt(var_noisy), "sd_clean": np.sqrt(var_clean), "sd_noise": np.sqrt(var_noise),
        "mean_noise": noise.mean(axis=0),
        "snr_variance_ratio": var_clean / var_noise,
        "noise_share_of_feature_variance": var_noise / var_noisy,
        "corr_clean_noise": [float(np.corrcoef(clean[:, d], noise[:, d])[0, 1]) for d in range(D)],
    })
    frame["distance_weight_raw"] = var_noisy / var_noisy.sum()  # share of E||x - x'||^2, raw scaling
    frame["distance_weight_standardized"] = 1.0 / D  # every standardized feature contributes 2 to E||u - u'||^2
    frame["standardization_upweighting"] = frame["distance_weight_standardized"] / frame["distance_weight_raw"]
    return frame


def noise_share_summary(frame, label):
    """Share of the expected squared pairwise distance that is measurement noise, raw versus standardized."""
    var_noisy = frame["sd_noisy"].to_numpy() ** 2
    var_noise = frame["sd_noise"].to_numpy() ** 2
    snr = frame["snr_variance_ratio"].to_numpy()
    rho = pd.Series(frame["standardization_upweighting"]).corr(pd.Series(frame["noise_share_of_feature_variance"]),
                                                              method="spearman")
    return {"inputs": label, "n_features": int(len(frame)),
            "noise_share_raw": float(var_noise.sum() / var_noisy.sum()),
            "noise_share_standardized": float(np.mean(var_noise / var_noisy)),
            "snr_min": float(snr.min()), "snr_median": float(np.median(snr)), "snr_max": float(snr.max()),
            "n_features_snr_below_1": int((snr < 1).sum()),
            "upweighting_min": float(frame["standardization_upweighting"].min()),
            "upweighting_max": float(frame["standardization_upweighting"].max()),
            "spearman_upweighting_vs_noise_share": float(rho)}


def _distance_stats(points):
    d = pdist(points)
    q = np.quantile(d, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    full = squareform(d)
    np.fill_diagonal(full, np.inf)
    nn = full.min(axis=1)  # nearest other training row
    return {"n_pairs": int(d.size), "min": q[0], "p01": q[1], "p05": q[2], "p25": q[3], "median": q[4], "p75": q[5],
            "p95": q[6], "max": q[7], "mean": float(d.mean()), "rms": float(np.sqrt(np.mean(d * d))),
            "nn_median": float(np.median(nn)), "nn_p05": float(np.quantile(nn, 0.05)),
            "nn_p95": float(np.quantile(nn, 0.95))}


def distance_table(X, X_clean, spaces):
    """Pairwise Euclidean distances between the training rows in each input space, noisy and clean inputs.

    ``spaces = {name: (columns, mode)}``; the clean inputs are scaled with the scaler fitted on the noisy inputs
    (what the GP uses), so the clean distances show the noise-free geometry in the same coordinates.
    """
    rows = []
    for name, (columns, mode) in spaces.items():
        noisy = X[columns].to_numpy(float)
        clean = X_clean[[c for c in columns if c in X_clean.columns]].to_numpy(float) \
            if all(c in X_clean.columns for c in columns) else None
        mean = noisy.mean(axis=0)
        sd = noisy.std(axis=0)
        sd[sd < 10 * np.finfo(float).eps] = 1.0
        if mode == "raw_pu":
            scale = np.ones_like(sd)
        elif mode == "raw_internal":
            scale = np.full_like(sd, common_scale(noisy.var(axis=0)))
        else:
            scale = sd
        for data, values in (("noisy", noisy), ("clean", clean)):
            if values is None:
                continue
            u = (values - mean) / scale
            rows.append({"space": name, "scaling": mode, "data": data, "n_features": len(columns),
                         "expected_rms_distance": float(np.sqrt(2.0 * (((noisy - mean) / scale) ** 2).mean(axis=0).sum())),
                         **_distance_stats(u)})
    return pd.DataFrame(rows)
