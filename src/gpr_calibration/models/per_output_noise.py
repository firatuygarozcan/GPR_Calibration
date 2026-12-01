"""Shared-kernel multi-output GP with one learned noise level per output.

Variant of ``gpytorch_models.SharedKernelGP`` (which stays the default and is
not modified). All ``T`` outputs still share the latent kernel

    K_f = c * RBF(l)

but every output ``i`` has its own homoskedastic noise ``w_i``:

    K_i = K_f + (w_i + alpha) * I            (alpha = GPR_ALPHA, training jitter)

    LML = sum_i [ -1/2 y_i^T K_i^{-1} y_i - 1/2 log|K_i| - n/2 log(2 pi) ]

Parameters are ``[log c, log l, log w_1, ..., log w_T]`` (``T + 2``), optimized
with L-BFGS-B in float64 inside the same box bounds as the shared model (the
noise bound of ``KernelSpec`` applies to every ``w_i``).

Two implementations of the same mathematics
-------------------------------------------
* **Fast path** (training and prediction). All ``K_i`` share the eigenvectors of
  ``K_f = Q diag(lam) Q^T``, so one symmetric eigendecomposition per likelihood
  evaluation serves all outputs. With ``Yt = Q^T Y`` and
  ``d_ji = lam_j + w_i + alpha``:

      LML = sum_ij [ -1/2 Yt_ji^2 / d_ji - 1/2 log d_ji ] - n T / 2 * log(2 pi)

  The gradient is analytic; ``torch.linalg.eigh`` is never differentiated
  (``K_f`` is numerically low-rank with many near-equal eigenvalues, which makes
  that gradient unstable):

      dLML/dw_i = 1/2 sum_j [ Yt_ji^2 / d_ji^2 - 1 / d_ji ]
      G = dLML/dK_f = 1/2 Q [ A A^T - diag(sum_i 1/d_ji) ] Q^T,     A = Yt / d

  The gradients for ``log c`` and ``log l`` are obtained by contracting the
  detached ``G`` with ``K_f`` through autograd.
* **Reference path** (tests only): a loop over outputs with one Cholesky
  factorization per output.

Prediction for output ``i`` (normalized units), ``k_* = K_f(x_*, X)``,
``M = k_* Q``:

    mean_i       = k_*^T K_i^{-1} y_i       = (M A)_i
    latent_i     = c - k_*^T K_i^{-1} k_*   = c - (M**2) (1/d)_i     (clamped at 0)
    predictive_i = latent_i + w_i

Both variances are output specific, i.e. ``(n*, T)`` instead of the shared
model's ``(n*,)``. ``alpha`` is never added at test points.
"""

from __future__ import annotations

import contextlib
import math
import time
import warnings
from dataclasses import asdict

import gpytorch
import linear_operator
import numpy as np
import pandas as pd
import scipy.optimize
import torch

from ..config import GPR_ALPHA
from .shared_kernel import (
    CHECKPOINT_FORMAT as SHARED_CHECKPOINT_FORMAT,
    DEFAULT_KERNEL_SPEC,
    DTYPE,
    LOG_2PI,
    GPyTorchDSSEGaussianProcess,
    KernelSpec,
    LogSpaceBox,
    _default_dtype,
    exact_settings,
)

NOISE_MODEL = "per_output"
PER_OUTPUT_CHECKPOINT_FORMAT = "phi_gpr_per_output_noise_gp_v1"
PER_OUTPUT_MODEL_TYPE = "gpytorch_shared_kernel_per_output_noise_exact_gp"
WARM_START_FITTED_HERE = "shared_model_fitted_in_process"
# LAPACK's symmetric eigensolver scales badly with very many threads (measured on a
# 96-thread machine, n = 2880: 20 s with 96 threads, 1.5 s with 16). The cap is
# applied only around the eigendecomposition and restored afterwards.
EIGH_MAX_THREADS = 16


@contextlib.contextmanager
def _limited_threads(limit=EIGH_MAX_THREADS):
    previous = torch.get_num_threads()
    if previous > limit:
        torch.set_num_threads(limit)
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


class PerOutputNoiseGP(torch.nn.Module):
    """Exact GP: one shared ``ScaleKernel(RBFKernel)``, one noise level per output.

    ``train_y`` has shape ``(n, T)`` (normalized targets). The kernel module is
    built exactly like in ``SharedKernelGP`` so that ``K_f`` is numerically the
    same matrix for the same ``(c, l)``.
    """

    def __init__(self, train_x, train_y, kernel_spec=DEFAULT_KERNEL_SPEC, alpha=GPR_ALPHA):
        super().__init__()
        train_x = torch.as_tensor(train_x, dtype=DTYPE)
        train_y = torch.as_tensor(train_y, dtype=DTYPE)
        if train_y.ndim != 2 or train_x.ndim != 2 or train_y.shape[0] != train_x.shape[0]:
            raise ValueError("train_x must be (n, d) and train_y must be (n, T).")
        self.train_x = train_x
        self.train_y = train_y.contiguous()
        self.kernel_spec = kernel_spec
        self.alpha = float(alpha)
        with _default_dtype(DTYPE):
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(
                    lengthscale_constraint=LogSpaceBox(*kernel_spec.length_scale_bounds)
                ),
                outputscale_constraint=LogSpaceBox(*kernel_spec.constant_value_bounds),
            )
        self.raw_noise = torch.nn.Parameter(
            torch.full((self.n_outputs,), math.log(kernel_spec.noise_level), dtype=DTYPE)
        )
        self.to(DTYPE)
        self.set_hyperparameters(kernel_spec.constant_value, kernel_spec.length_scale, kernel_spec.noise_level)
        self._prediction_cache = None

    # -- parameters ---------------------------------------------------------

    @property
    def n_outputs(self):
        return int(self.train_y.shape[1])

    @property
    def n_parameters(self):
        return self.n_outputs + 2

    def _kernel_parameters(self):
        return [self.covar_module.raw_outputscale, self.covar_module.base_kernel.raw_lengthscale]

    def theta(self):
        """``[log c, log l, log w_1, ..., log w_T]``."""
        head = [float(p.detach().reshape(-1)[0]) for p in self._kernel_parameters()]
        return np.concatenate([head, self.raw_noise.detach().numpy().astype(float)])

    def set_theta(self, theta):
        theta = np.asarray(theta, dtype=float).reshape(self.n_parameters)
        with torch.no_grad():
            for parameter, value in zip(self._kernel_parameters(), theta[:2]):
                parameter.fill_(float(value))
            self.raw_noise.copy_(torch.as_tensor(theta[2:], dtype=DTYPE))
        self._prediction_cache = None

    def set_hyperparameters(self, constant_value, length_scale, noise_levels):
        noise = np.broadcast_to(np.asarray(noise_levels, dtype=float), (self.n_outputs,))
        self.set_theta(np.log(np.concatenate([[float(constant_value), float(length_scale)], noise])))

    def noise_levels(self):
        return np.exp(self.raw_noise.detach().numpy().astype(float))

    def hyperparameters(self):
        theta = self.theta()
        noise = np.exp(theta[2:])
        return {
            "constant_value": float(np.exp(theta[0])),
            "length_scale": float(np.exp(theta[1])),
            # Single-number summary for code that expects one noise level.
            "noise_level": float(np.median(noise)),
            "noise_levels": [float(value) for value in noise],
        }

    # -- kernel ---------------------------------------------------------------

    def signal_covariance(self):
        """Dense ``K_f = c R`` on the training inputs (autograd-enabled)."""
        with exact_settings():
            return self.covar_module(self.train_x).to_dense()

    @staticmethod
    def _eigendecomposition(signal):
        """``K_f = Q diag(lam) Q^T`` without autograd; tiny negative ``lam`` -> 0."""
        with torch.no_grad(), _limited_threads():
            eigenvalues, eigenvectors = torch.linalg.eigh(signal.detach())
            return eigenvalues.clamp_min(0.0), eigenvectors

    # -- fast path -------------------------------------------------------------

    def _fast_terms(self, signal):
        eigenvalues, eigenvectors = self._eigendecomposition(signal)
        with torch.no_grad():
            noise = torch.exp(self.raw_noise.detach())
            rotated = eigenvectors.T @ self.train_y  # Yt (n, T)
            d = eigenvalues[:, None] + noise[None, :] + self.alpha  # (n, T)
            weights = rotated / d  # A (n, T)
        return eigenvalues, eigenvectors, noise, rotated, d, weights

    def log_marginal_likelihood(self):
        """Fast-path LML (sum over outputs, normalized targets)."""
        with torch.no_grad():
            _, _, _, rotated, d, _ = self._fast_terms(self.signal_covariance())
            n, n_outputs = rotated.shape
            return float(
                -0.5 * (rotated * rotated / d).sum() - 0.5 * torch.log(d).sum() - n * n_outputs / 2.0 * LOG_2PI
            )

    def log_marginal_likelihood_and_gradient(self):
        """Fast-path LML and its analytic gradient w.r.t. ``theta`` (log parameters)."""
        signal = self.signal_covariance()
        _, eigenvectors, noise, rotated, d, weights = self._fast_terms(signal)
        with torch.no_grad():
            n, n_outputs = rotated.shape
            inverse_d = 1.0 / d
            lml = -0.5 * (rotated * weights).sum() - 0.5 * torch.log(d).sum() - n * n_outputs / 2.0 * LOG_2PI
            gradient_noise = 0.5 * ((weights * weights).sum(dim=0) - inverse_d.sum(dim=0))
            gradient_log_noise = gradient_noise * noise
            projected = eigenvectors @ weights  # Q A = K_i^{-1} y_i per column
            trace_weights = inverse_d.sum(dim=1)  # sum_i 1/d_ji
            signal_gradient = 0.5 * (
                projected @ projected.T - (eigenvectors * trace_weights[None, :]) @ eigenvectors.T
            )
        # Chain rule to (log c, log l): contract the detached dLML/dK_f with K_f.
        contraction = (signal_gradient.detach() * signal).sum()
        gradient_kernel = torch.autograd.grad(contraction, self._kernel_parameters())
        gradient = np.concatenate(
            [[float(g.reshape(-1)[0]) for g in gradient_kernel], gradient_log_noise.numpy().astype(float)]
        )
        return float(lml), gradient

    def _cache(self):
        if self._prediction_cache is None:
            with torch.no_grad():
                _, eigenvectors, noise, _, d, weights = self._fast_terms(self.signal_covariance())
                self._prediction_cache = (eigenvectors, weights, 1.0 / d, noise)
        return self._prediction_cache

    def _cross(self, x):
        with torch.no_grad(), exact_settings():
            cross = self.covar_module(x, self.train_x).to_dense()  # (n*, n)
            prior_diag = self.covar_module(x, diag=True)  # (n*,) = c
        return cross, prior_diag

    def latent_moments(self, x):
        """Fast path: latent mean ``(n*, T)`` and latent variance ``(n*, T)`` (not clamped)."""
        x = torch.as_tensor(x, dtype=DTYPE)
        eigenvectors, weights, inverse_d, _ = self._cache()
        cross, prior_diag = self._cross(x)
        with torch.no_grad():
            rotated_cross = cross @ eigenvectors  # M (n*, n)
            mean = rotated_cross @ weights
            variance = prior_diag[:, None] - (rotated_cross * rotated_cross) @ inverse_d
        return mean, variance

    def latent_covariance(self, x):
        """Dense latent posterior covariance per output, shape ``(T, n*, n*)``."""
        x = torch.as_tensor(x, dtype=DTYPE)
        eigenvectors, _, inverse_d, _ = self._cache()
        cross, _ = self._cross(x)
        with torch.no_grad(), exact_settings():
            prior = self.covar_module(x).to_dense()
            rotated_cross = cross @ eigenvectors
            reduction = torch.einsum("aj,jt,bj->tab", rotated_cross, inverse_d, rotated_cross)
        return prior[None, :, :] - reduction

    def latent_posterior(self, x):
        """Latent ``p(f* | y)`` as a batch MVN (batch ``T``, event ``n*``)."""
        mean, _ = self.latent_moments(x)
        return gpytorch.distributions.MultivariateNormal(mean.T.contiguous(), self.latent_covariance(x))

    def predictive(self, x):
        """Predictive ``p(y* | y)``: latent posterior plus the output's own ``w_i``."""
        mean, _ = self.latent_moments(x)
        covariance = self.latent_covariance(x)
        noise = torch.as_tensor(self.noise_levels(), dtype=DTYPE)
        eye = torch.eye(covariance.shape[-1], dtype=DTYPE)
        return gpytorch.distributions.MultivariateNormal(
            mean.T.contiguous(), covariance + noise[:, None, None] * eye[None, :, :]
        )

    # -- reference path (tests only) ------------------------------------------

    def reference_log_marginal_likelihood(self):
        """Loop over outputs, one Cholesky per output (slow; validates the fast path)."""
        with torch.no_grad():
            signal = self.signal_covariance()
            n = signal.shape[0]
            eye = torch.eye(n, dtype=DTYPE)
            noise = torch.exp(self.raw_noise)
            total = 0.0
            for i in range(self.n_outputs):
                factor = torch.linalg.cholesky(signal + (noise[i] + self.alpha) * eye)
                target = self.train_y[:, i : i + 1]
                solved = torch.cholesky_solve(target, factor)
                total += float(
                    -0.5 * (target * solved).sum() - torch.log(torch.diagonal(factor)).sum() - n / 2.0 * LOG_2PI
                )
            return total

    def reference_moments(self, x):
        """Loop over outputs: latent mean, latent and predictive variance, each ``(n*, T)``."""
        x = torch.as_tensor(x, dtype=DTYPE)
        cross, prior_diag = self._cross(x)
        with torch.no_grad():
            signal = self.signal_covariance()
            eye = torch.eye(signal.shape[0], dtype=DTYPE)
            noise = torch.exp(self.raw_noise)
            means, latents = [], []
            for i in range(self.n_outputs):
                factor = torch.linalg.cholesky(signal + (noise[i] + self.alpha) * eye)
                means.append(cross @ torch.cholesky_solve(self.train_y[:, i : i + 1], factor))
                v = torch.linalg.solve_triangular(factor, cross.T, upper=False)
                latents.append((prior_diag - (v * v).sum(dim=0))[:, None])
            mean = torch.cat(means, dim=1)
            latent = torch.cat(latents, dim=1)
        return mean, latent, latent + noise[None, :]


# ---------------------------------------------------------------------------
# DSSE wrapper (same public interface as GPyTorchDSSEGaussianProcess)
# ---------------------------------------------------------------------------


class PerOutputNoiseDSSEGaussianProcess(GPyTorchDSSEGaussianProcess):
    """Shared-kernel multi-output GP with one learned noise level per output.

    Public interface as ``GPyTorchDSSEGaussianProcess``: ``fit``, ``predict``
    (frames in physical units, same columns/index), ``predict_normalized``,
    ``distributions``, ``kernel_summary``, ``save``/``load``. Differences:

    * variances returned by ``predict_normalized`` have shape ``(n*, T)``;
    * ``hyperparameters()["noise_level"]`` is the *median* of the ``w_i`` (for
      code that expects one number); ``["noise_levels"]`` holds all of them;
    * ``fit`` warm starts from the fitted shared model.
    """

    noise_model = NOISE_MODEL

    def __init__(self, kernel_spec=DEFAULT_KERNEL_SPEC, alpha=GPR_ALPHA, target_label="voltage", verbose=True):
        super().__init__(kernel_spec=kernel_spec, alpha=alpha, target_label=target_label, verbose=verbose)
        self.warm_start = None
        self.fit_seconds_ = None

    # -- fitting ---------------------------------------------------------------

    def _prepare(self, X, Y):
        if not isinstance(Y, pd.DataFrame):
            Y = pd.DataFrame(Y, index=X.index)
        if len(X) != len(Y):
            raise ValueError("X and Y must contain the same number of samples.")
        self.target_columns = list(Y.columns)
        self.input_columns = list(X.columns) if isinstance(X, pd.DataFrame) else None
        X_scaled = self.scaler.fit_transform(X)
        y = Y.to_numpy(float)
        self.y_train_mean_ = np.mean(y, axis=0)
        # Same normalization as the shared model (sklearn's _handle_zeros_in_scale).
        std = np.std(y, axis=0)
        std[std < 10 * np.finfo(std.dtype).eps] = 1.0
        self.y_train_std_ = std
        y_normalized = (y - self.y_train_mean_) / self.y_train_std_
        self.model = PerOutputNoiseGP(X_scaled, y_normalized, self.kernel_spec, self.alpha)
        return X_scaled, y_normalized

    def _bounds(self):
        kernel_bounds = self.kernel_spec.log_bounds()
        return kernel_bounds[:2] + [kernel_bounds[2]] * self.model.n_outputs

    def _shared_warm_start(self, X, Y, shared_model, source):
        """Fitted shared model -> start values (c, l from it, every w_i = w)."""
        seconds = 0.0
        if shared_model is None:
            start = time.perf_counter()
            shared_model = GPyTorchDSSEGaussianProcess(
                kernel_spec=self.kernel_spec, alpha=self.alpha, target_label=self.target_label, verbose=False
            ).fit(X, Y)
            seconds = time.perf_counter() - start
            source = WARM_START_FITTED_HERE
        else:
            same = (
                list(shared_model.target_columns) == list(self.target_columns)
                and np.array_equal(shared_model.model.train_inputs[0].numpy(), self.model.train_x.numpy())
                and np.array_equal(shared_model.model.train_targets.T.numpy(), self.model.train_y.numpy())
            )
            if not same:
                raise ValueError("The shared warm-start model was not fitted on the same training data.")
            if shared_model.kernel_spec != self.kernel_spec or float(shared_model.alpha) != self.alpha:
                raise ValueError("The shared warm-start model uses a different kernel specification or alpha.")
        h = shared_model.hyperparameters()
        self.warm_start = {
            "source": str(source or "shared_model_passed_by_caller"),
            "constant_value": h["constant_value"],
            "length_scale": h["length_scale"],
            "noise_level": h["noise_level"],
            "shared_log_marginal_likelihood": float(shared_model.log_marginal_likelihood_value_),
            "shared_hyperparameters_source": shared_model.hyperparameters_source,
            "shared_optimizer_result": shared_model.optimizer_result,
            "shared_fit_seconds_in_process": seconds,
        }
        return np.log(
            np.concatenate(
                [[h["constant_value"], h["length_scale"]], np.full(self.model.n_outputs, h["noise_level"])]
            )
        ), seconds

    def fit(self, X, Y, hyperparameters=None, theta=None, shared_model=None, warm_start_source=None):
        """Fit on training rows only.

        Default: warm start from the fitted shared model (``shared_model`` if
        given and fitted on the same data, otherwise a shared model is fitted
        here first) and optimize all ``T + 2`` parameters.

        ``hyperparameters`` (``constant_value``, ``length_scale`` and either
        ``noise_levels`` (T values) or one ``noise_level`` for all outputs) or
        ``theta`` (``[log c, log l, log w_1..log w_T]``) fixes the parameters
        instead of optimizing them.
        """
        if hyperparameters is not None and theta is not None:
            raise ValueError("Pass either hyperparameters or theta, not both.")
        X_scaled, _ = self._prepare(X, Y)
        if self.verbose:
            print(
                f"\nTraining one season-specific multi-output GPyTorch GP with per-output noise "
                f"({self.target_label}) on all training samples"
            )
        warm_seconds, optimize_seconds = 0.0, 0.0
        if hyperparameters is not None or theta is not None:
            if theta is not None:
                self.model.set_theta(theta)
            else:
                noise = hyperparameters.get("noise_levels", hyperparameters.get("noise_level"))
                self.model.set_hyperparameters(
                    hyperparameters["constant_value"], hyperparameters["length_scale"], noise
                )
            self.hyperparameters_source = "fixed"
            self.optimization_log = []
            self.optimizer_result = None
            self.warm_start = None
        else:
            start_theta, warm_seconds = self._shared_warm_start(X, Y, shared_model, warm_start_source)
            start = time.perf_counter()
            self._optimize(start_theta)
            optimize_seconds = time.perf_counter() - start
            self.hyperparameters_source = "lbfgsb_log_marginal_likelihood_warm_start_shared"
        self.model.eval()
        self.log_marginal_likelihood_value_ = self.model.log_marginal_likelihood()
        self.model._cache()
        self.fit_seconds_ = {
            "warm_start_shared_fit_seconds": float(warm_seconds),
            "per_output_optimization_seconds": float(optimize_seconds),
        }
        if self.verbose:
            print(
                f"  fitted one GPyTorch GP: {X_scaled.shape[1]} inputs → "
                f"{len(self.target_columns)} {self.target_label} outputs (per-output noise)"
            )
        return self

    def _optimize(self, start_theta):
        model = self.model
        model.train()
        log = []
        state = {"iteration": 0}

        def objective(theta):
            model.set_theta(theta)
            value, gradient = model.log_marginal_likelihood_and_gradient()
            log.append(self._log_row(state["iteration"], theta, value, gradient, accepted=False))
            return -value, -gradient

        def callback(theta):
            state["iteration"] += 1
            for row in reversed(log):
                if np.array_equal(row["_theta"], theta):
                    row["accepted_iterate"] = True
                    row["lbfgsb_iteration"] = state["iteration"]
                    break

        result = scipy.optimize.minimize(
            objective,
            np.asarray(start_theta, dtype=float),
            method="L-BFGS-B",
            jac=True,
            bounds=self._bounds(),
            callback=callback,
        )
        if not result.success:
            warnings.warn(f"L-BFGS-B did not report convergence: {result.message}", RuntimeWarning)
        model.set_theta(result.x)
        self.optimizer_result = {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "n_iterations": int(result.nit),
            "n_function_evaluations": int(result.nfev),
            "final_negative_lml": float(result.fun),
            "log_marginal_likelihood_at_warm_start": float(log[0]["log_marginal_likelihood"]),
        }
        self.optimization_log = log

    @staticmethod
    def _log_row(iteration, theta, lml, gradient, accepted):
        theta = np.asarray(theta, dtype=float)
        log_noise = theta[2:]
        gradient = np.asarray(gradient, dtype=float)
        return {
            "_theta": theta.copy(),
            "evaluation": None,
            "lbfgsb_iteration": iteration,
            "accepted_iterate": accepted,
            "log_constant_value": float(theta[0]),
            "log_length_scale": float(theta[1]),
            # Single-number columns hold the median over outputs (shared format).
            "log_noise_level": float(np.median(log_noise)),
            "constant_value": float(np.exp(theta[0])),
            "length_scale": float(np.exp(theta[1])),
            "noise_level": float(np.exp(np.median(log_noise))),
            "log_marginal_likelihood": float(lml),
            "grad_log_constant_value": float(gradient[0]),
            "grad_log_length_scale": float(gradient[1]),
            "grad_log_noise_level": float(np.median(gradient[2:])),
            "noise_level_min": float(np.exp(log_noise.min())),
            "noise_level_max": float(np.exp(log_noise.max())),
            "grad_log_noise_level_max_abs": float(np.abs(gradient[2:]).max()),
            "gradient_max_abs": float(np.abs(gradient).max()),
        }

    def optimization_frame(self):
        frame = pd.DataFrame([{k: v for k, v in row.items() if k != "_theta"} for row in self.optimization_log])
        if not frame.empty:
            frame["evaluation"] = np.arange(1, len(frame) + 1)
        return frame

    # -- prediction ------------------------------------------------------------

    def predict_normalized(self, X):
        """Normalized latent mean, latent and predictive variance, each ``(n*, T)``."""
        self._check_fitted()
        mean, latent_variance = self.model.latent_moments(self.transform_inputs(X))
        latent_variance = latent_variance.numpy()
        predictive_variance = latent_variance + self.model.noise_levels()[None, :]
        return (
            mean.numpy(),
            np.clip(latent_variance, 0.0, None),
            np.clip(predictive_variance, 0.0, None),
        )

    def predict(self, X, return_latent=False):
        """Predictive mean/std in physical units (std of output i includes its ``w_i``)."""
        mean, latent_variance, predictive_variance = self.predict_normalized(X)
        variance = latent_variance if return_latent else predictive_variance
        mean = self.y_train_std_ * mean + self.y_train_mean_
        std = np.sqrt(variance) * self.y_train_std_[None, :]
        index = X.index if hasattr(X, "index") else None
        return (
            pd.DataFrame(mean, index=index, columns=self.target_columns),
            pd.DataFrame(std, index=index, columns=self.target_columns),
        )

    # -- kernel access ---------------------------------------------------------

    def noise_levels(self):
        return self.model.noise_levels()

    def _noise_bound_flags(self, rtol=1e-5):
        low, high = self.kernel_spec.noise_level_bounds
        log_noise = np.log(self.noise_levels())
        return np.abs(log_noise - math.log(low)) <= rtol, np.abs(log_noise - math.log(high)) <= rtol

    def noise_table(self):
        """One row per output: learned noise, target scale and bound flags."""
        self._check_fitted()
        noise = self.noise_levels()
        at_lower, at_upper = self._noise_bound_flags()
        return pd.DataFrame(
            {
                "target_column": list(self.target_columns),
                "noise_level": noise,
                "noise_std_normalized": np.sqrt(noise),
                "y_train_std": self.y_train_std_,
                "noise_std_physical": np.sqrt(noise) * self.y_train_std_,
                "at_lower_bound": at_lower,
                "at_upper_bound": at_upper,
            }
        )

    def kernel_string(self):
        h = self.hyperparameters()
        noise = np.asarray(h["noise_levels"])
        return (
            f"ScaleKernel(c={h['constant_value']:.6g}) * RBFKernel(l={h['length_scale']:.6g}) "
            f"+ per-output learned noise w_i in [{noise.min():.6g}, {noise.max():.6g}] "
            f"(median {np.median(noise):.6g}, {len(noise)} outputs) (+ train jitter alpha={self.alpha:.1e})"
        )

    def bound_flags(self, rtol=1e-5):
        """Bound flags; ``noise_level`` summarizes all outputs (e.g. ``lower(2)``)."""
        h = self.hyperparameters()
        spec = self.kernel_spec
        flags = {}
        for name, (low, high) in {
            "constant_value": spec.constant_value_bounds,
            "length_scale": spec.length_scale_bounds,
        }.items():
            value = h[name]
            if abs(math.log(value) - math.log(low)) <= rtol:
                flags[name] = "lower"
            elif abs(math.log(value) - math.log(high)) <= rtol:
                flags[name] = "upper"
            else:
                flags[name] = ""
        at_lower, at_upper = self._noise_bound_flags(rtol)
        parts = []
        if at_lower.any():
            parts.append(f"lower({int(at_lower.sum())})")
        if at_upper.any():
            parts.append(f"upper({int(at_upper.sum())})")
        flags["noise_level"] = ";".join(parts)
        return flags

    def kernel_summary(self):
        if self.model is None:
            return pd.DataFrame()
        h = self.hyperparameters()
        flags = self.bound_flags()
        noise = np.asarray(h["noise_levels"])
        at_lower, at_upper = self._noise_bound_flags()
        row = {
            "model_type": "single_multioutput_gpr_per_output_noise",
            "backend": self.backend,
            "n_outputs": len(self.target_columns),
            "optimized_kernel": self.kernel_string(),
            "constant_value": h["constant_value"],
            "rbf_length_scale": h["length_scale"],
            "white_noise_level": h["noise_level"],  # median over outputs
            "alpha": self.alpha,
            "log_marginal_likelihood": float(self.log_marginal_likelihood_value_),
            "hyperparameters_source": self.hyperparameters_source,
            "constant_value_at_bound": flags["constant_value"],
            "length_scale_at_bound": flags["length_scale"],
            "noise_level_at_bound": flags["noise_level"],
        }
        if self.optimizer_result is not None:
            row.update(
                {
                    "optimizer_success": self.optimizer_result["success"],
                    "optimizer_iterations": self.optimizer_result["n_iterations"],
                    "optimizer_function_evaluations": self.optimizer_result["n_function_evaluations"],
                }
            )
        row.update(
            {
                "noise_model": self.noise_model,
                "white_noise_level_definition": "median of the per-output noise levels",
                "white_noise_level_min": float(noise.min()),
                "white_noise_level_max": float(noise.max()),
                "white_noise_level_geometric_mean": float(np.exp(np.mean(np.log(noise)))),
                "n_noise_levels_at_lower_bound": int(at_lower.sum()),
                "n_noise_levels_at_upper_bound": int(at_upper.sum()),
            }
        )
        if self.warm_start is not None:
            row.update(
                {
                    "warm_start_source": self.warm_start["source"],
                    "warm_start_constant_value": self.warm_start["constant_value"],
                    "warm_start_length_scale": self.warm_start["length_scale"],
                    "warm_start_noise_level": self.warm_start["noise_level"],
                    "warm_start_shared_log_marginal_likelihood": self.warm_start["shared_log_marginal_likelihood"],
                }
            )
        if self.optimizer_result is not None:
            row["log_marginal_likelihood_at_warm_start"] = self.optimizer_result.get(
                "log_marginal_likelihood_at_warm_start"
            )
        if self.fit_seconds_ is not None:
            row.update(self.fit_seconds_)
        return pd.DataFrame([row])

    # -- checkpointing ---------------------------------------------------------

    def checkpoint(self):
        self._check_fitted()
        return {
            "format": PER_OUTPUT_CHECKPOINT_FORMAT,
            "model_type": PER_OUTPUT_MODEL_TYPE,
            "noise_model": self.noise_model,
            "target_label": self.target_label,
            "target_columns": list(self.target_columns),
            "input_columns": self.input_columns,
            "kernel_spec": asdict(self.kernel_spec),
            "alpha": self.alpha,
            "theta": self.model.theta().tolist(),
            "hyperparameters": self.hyperparameters(),
            "hyperparameters_source": self.hyperparameters_source,
            "log_marginal_likelihood": self.log_marginal_likelihood_value_,
            "optimizer_result": self.optimizer_result,
            "warm_start": self.warm_start,
            "fit_seconds": self.fit_seconds_,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "scaler_var": self.scaler.var_.tolist(),
            "scaler_n_samples_seen": int(self.scaler.n_samples_seen_),
            "y_train_mean": self.y_train_mean_.tolist(),
            "y_train_std": self.y_train_std_.tolist(),
            "train_x_scaled": self.model.train_x.detach().clone(),
            "train_y_normalized": self.model.train_y.detach().clone(),
            "state_dict": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
            "versions": {
                "torch": torch.__version__,
                "gpytorch": gpytorch.__version__,
                "linear_operator": linear_operator.__version__,
            },
        }

    @classmethod
    def load(cls, path, verbose=False):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != PER_OUTPUT_CHECKPOINT_FORMAT:
            raise RuntimeError(f"Unsupported checkpoint format in {path}.")
        spec = KernelSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in payload["kernel_spec"].items()})
        obj = cls(kernel_spec=spec, alpha=payload["alpha"], target_label=payload["target_label"], verbose=verbose)
        obj.target_columns = list(payload["target_columns"])
        obj.input_columns = payload.get("input_columns")
        obj.scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=float)
        obj.scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=float)
        obj.scaler.var_ = np.asarray(payload["scaler_var"], dtype=float)
        obj.scaler.n_samples_seen_ = payload["scaler_n_samples_seen"]
        obj.scaler.n_features_in_ = len(obj.scaler.mean_)
        if obj.input_columns is not None:
            obj.scaler.feature_names_in_ = np.asarray(obj.input_columns, dtype=object)
        obj.y_train_mean_ = np.asarray(payload["y_train_mean"], dtype=float)
        obj.y_train_std_ = np.asarray(payload["y_train_std"], dtype=float)
        obj.model = PerOutputNoiseGP(payload["train_x_scaled"], payload["train_y_normalized"], spec, obj.alpha)
        obj.model.load_state_dict(payload["state_dict"])
        obj.model._prediction_cache = None
        obj.model.eval()
        obj.log_marginal_likelihood_value_ = payload["log_marginal_likelihood"]
        obj.optimizer_result = payload.get("optimizer_result")
        obj.hyperparameters_source = payload.get("hyperparameters_source")
        obj.warm_start = payload.get("warm_start")
        obj.fit_seconds_ = payload.get("fit_seconds")
        if not np.array_equal(obj.model.theta(), np.asarray(payload["theta"], dtype=float)):
            raise RuntimeError("Checkpoint hyperparameters were not restored exactly.")
        return obj


def load_gpytorch_checkpoint(path):
    """Load a ``.pth`` model, dispatching on the checkpoint format."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_format = payload.get("format")
    del payload
    if checkpoint_format == PER_OUTPUT_CHECKPOINT_FORMAT:
        return PerOutputNoiseDSSEGaussianProcess.load(path)
    if checkpoint_format == SHARED_CHECKPOINT_FORMAT:
        return GPyTorchDSSEGaussianProcess.load(path)
    raise RuntimeError(f"Unsupported checkpoint format {checkpoint_format!r} in {path}.")
