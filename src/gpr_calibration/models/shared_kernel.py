"""GPyTorch implementation of the shared-kernel multi-output DSSE Gaussian process.

This module re-implements the frozen sklearn reference model
(``dsse.build_kernel`` + ``dsse.DSSEGaussianProcess``) in GPyTorch so that the
project can later be extended with physics-informed / multi-output kernels.
The port reproduces the *same mathematical model*:

* Inputs are standardized with a ``StandardScaler`` fitted on training rows only.
* Each output column is normalized with its own training mean and population
  standard deviation (ddof=0); a standard deviation below ``10 * eps`` is
  replaced by 1, exactly as sklearn's ``_handle_zeros_in_scale``.
* Kernel ``k(x, x') = c * exp(-||x - x'||^2 / (2 l^2)) + w * delta(x, x')`` with an
  isotropic RBF (one length scale, no ARD).
* All T outputs share ``(c, l, w)``. The training covariance is a single matrix
  ``K = c * R + (w + alpha) * I`` with ``alpha = GPR_ALPHA`` (numerical jitter).
* The log marginal likelihood is the sum over outputs of the per-output exact
  Gaussian log likelihood of the normalized targets. ``K`` is factorized once
  (Cholesky) and all T right-hand sides are solved together.
* Hyperparameters are optimized in log space ``[log c, log l, log w]`` with
  ``scipy.optimize.minimize(method="L-BFGS-B")`` inside the same box bounds and
  from the same start as sklearn; gradients come from torch autograd.
* Prediction: ``mean = k_*^T K^{-1} y``; latent variance
  ``c - k_*^T K^{-1} k_*``; predictive variance additionally contains ``w``
  (sklearn's WhiteKernel is part of its kernel, so its ``predict`` standard
  deviation is the predictive one). ``alpha`` is never added at test points and
  negative variances are clipped to zero.
* Everything runs in ``torch.float64``.

GPyTorch mapping
----------------
``ScaleKernel(RBFKernel)`` holds ``c`` and ``l``. A
``FixedNoiseGaussianLikelihood`` holds the fixed per-training-point jitter
``alpha`` (sklearn documents ``alpha`` as additional training-observation noise)
plus the learned homoskedastic noise ``w`` (sklearn's WhiteKernel). GPyTorch's
own Batch-Independent-Multioutput example is deliberately *not* used: it learns
separate hyperparameters per output and is therefore a different model.

Note on noise semantics: the likelihood noise ``w`` is an *output-side* iid
residual term learned from the targets. It is not the same thing as the input
measurement noise that ``dsse.add_measurement_noise`` adds to P/Q/|V| inputs.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from dataclasses import asdict, dataclass

import gpytorch
import linear_operator
import numpy as np
import pandas as pd
import scipy.optimize
import torch
from linear_operator.operators import DenseLinearOperator, MatmulLinearOperator
from sklearn.preprocessing import StandardScaler

from ..config import GPR_ALPHA

DTYPE = torch.float64
CHECKPOINT_FORMAT = "phi_gpr_shared_kernel_gp_v1"
MODEL_TYPE = "gpytorch_shared_kernel_exact_gp"
LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Hyperparameter specification (identical defaults to dsse.build_kernel)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelSpec:
    """Box bounds and start values of ``(c, l, w)``; defaults mirror sklearn."""

    constant_value_bounds: tuple = (1e-3, 1e3)
    length_scale_bounds: tuple = (1e-2, 1e3)
    noise_level_bounds: tuple = (1e-8, 1e0)
    constant_value: float = 1.0
    length_scale: float = 1.0
    noise_level: float = 1e-3

    def log_bounds(self):
        """L-BFGS-B bounds in the order of sklearn's ``kernel.theta``."""
        return [
            (math.log(self.constant_value_bounds[0]), math.log(self.constant_value_bounds[1])),
            (math.log(self.length_scale_bounds[0]), math.log(self.length_scale_bounds[1])),
            (math.log(self.noise_level_bounds[0]), math.log(self.noise_level_bounds[1])),
        ]

    def initial_theta(self):
        return np.log(
            np.array([self.constant_value, self.length_scale, self.noise_level], dtype=float)
        )


DEFAULT_KERNEL_SPEC = KernelSpec()
HYPERPARAMETER_NAMES = ("constant_value", "length_scale", "noise_level")

# Per-target specifications. Both targets are standardized per output before
# fitting (normalize_y), so the sklearn bounds are scale-free and are kept for
# the angle GP as well; the fitted values are checked against the bounds
# (``bound_flags``) and reported in kernel_hyperparameters.csv.
KERNEL_SPECS = {
    "vm_pu": DEFAULT_KERNEL_SPEC,
    "va_rel_degree": DEFAULT_KERNEL_SPEC,
}


class LogSpaceBox(gpytorch.constraints.Interval):
    """Constraint whose raw parameter is ``log(value)``.

    ``value = exp(raw)``. The box ``[lower, upper]`` is enforced on the raw
    (log) parameter by the L-BFGS-B bounds, exactly like sklearn optimizes
    ``kernel.theta``; no sigmoid squashing is used, so the optimizer sees the
    same parameterization and the same gradients as sklearn.
    """

    def __init__(self, lower_bound, upper_bound):
        with _default_dtype(DTYPE):
            super().__init__(
                lower_bound, upper_bound, transform=torch.exp, inv_transform=torch.log
            )

    def transform(self, tensor):
        return torch.exp(tensor)

    def inverse_transform(self, transformed_tensor):
        return torch.log(transformed_tensor)


@contextlib.contextmanager
def _default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@contextlib.contextmanager
def exact_settings():
    """Force dense Cholesky-based exact inference (no CG/Lanczos approximations).

    ``min_variance(0)`` keeps GPyTorch from flooring variances at 1e-10; negative
    numerical variances are clipped to 0 exactly as sklearn does.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(gpytorch.settings.max_cholesky_size(10**9))
        stack.enter_context(gpytorch.settings.fast_computations(False, False, False))
        stack.enter_context(gpytorch.settings.fast_pred_var(False))
        stack.enter_context(gpytorch.settings.skip_posterior_variances(False))
        stack.enter_context(gpytorch.settings.min_variance(float_value=0.0, double_value=0.0, half_value=0.0))
        yield


class NotPositiveDefiniteError(RuntimeError):
    pass


def make_likelihood(n_train, kernel_spec=DEFAULT_KERNEL_SPEC, alpha=GPR_ALPHA):
    """Fixed training jitter ``alpha`` + learned homoskedastic noise ``w``.

    GPyTorch normally rounds fixed noise up to ``min_fixed_noise`` (1e-6 for
    float64). That would silently replace sklearn's ``alpha=1e-10``; the floor
    is therefore disabled while the likelihood is constructed.
    """
    with gpytorch.settings.min_fixed_noise(float_value=0.0, double_value=0.0, half_value=0.0):
        likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
            noise=torch.full((int(n_train),), float(alpha), dtype=DTYPE),
            learn_additional_noise=True,
            noise_constraint=LogSpaceBox(*kernel_spec.noise_level_bounds),
        )
    likelihood = likelihood.to(DTYPE)
    if not torch.all(likelihood.noise_covar.noise == float(alpha)):
        raise RuntimeError("Training jitter alpha was modified by GPyTorch.")
    return likelihood


# ---------------------------------------------------------------------------
# GPyTorch model
# ---------------------------------------------------------------------------


class SharedKernelGP(gpytorch.models.ExactGP):
    """Exact GP with one ``ScaleKernel(RBFKernel)`` shared by all outputs.

    ``train_y`` has shape ``(n, T)`` (normalized targets); internally the
    targets are stored as ``train_targets`` with shape ``(T, n)``.

    * Training mode: ``model(train_x)`` returns the (unbatched) prior.
    * Eval mode: ``model(x)`` returns the **latent** posterior ``p(f* | y)`` as a
      batch ``MultivariateNormal`` with batch shape ``(T,)``; all outputs share
      one posterior covariance. ``model.predictive(x)`` (equivalently
      ``likelihood(model(x), noise=zeros)``) adds the learned noise ``w``.
    """

    def __init__(self, train_x, train_y, likelihood, kernel_spec=DEFAULT_KERNEL_SPEC):
        train_x = torch.as_tensor(train_x, dtype=DTYPE)
        train_y = torch.as_tensor(train_y, dtype=DTYPE)
        if train_y.ndim != 2 or train_x.ndim != 2 or train_y.shape[0] != train_x.shape[0]:
            raise ValueError("train_x must be (n, d) and train_y must be (n, T).")
        super().__init__(train_x, train_y.T.contiguous(), likelihood)
        self.kernel_spec = kernel_spec
        self.mean_module = gpytorch.means.ZeroMean()
        with _default_dtype(DTYPE):
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(
                    lengthscale_constraint=LogSpaceBox(*kernel_spec.length_scale_bounds)
                ),
                outputscale_constraint=LogSpaceBox(*kernel_spec.constant_value_bounds),
            )
        self.to(DTYPE)
        self.set_hyperparameters(
            kernel_spec.constant_value, kernel_spec.length_scale, kernel_spec.noise_level
        )
        self._prediction_cache = None

    # -- parameters ---------------------------------------------------------

    @property
    def n_outputs(self):
        return int(self.train_targets.shape[0])

    def _raw_parameters(self):
        return [
            self.covar_module.raw_outputscale,
            self.covar_module.base_kernel.raw_lengthscale,
            self.likelihood.second_noise_covar.raw_noise,
        ]

    def theta(self):
        """``[log c, log l, log w]`` (sklearn ``kernel_.theta`` order)."""
        return np.array([float(p.detach().reshape(-1)[0]) for p in self._raw_parameters()])

    def set_theta(self, theta):
        theta = np.asarray(theta, dtype=float).reshape(3)
        with torch.no_grad():
            for parameter, value in zip(self._raw_parameters(), theta):
                parameter.fill_(float(value))
        self._prediction_cache = None

    def set_hyperparameters(self, constant_value, length_scale, noise_level):
        self.set_theta(np.log([float(constant_value), float(length_scale), float(noise_level)]))

    def hyperparameters(self):
        c, length, w = np.exp(self.theta())
        return {"constant_value": float(c), "length_scale": float(length), "noise_level": float(w)}

    def training_jitter(self):
        return self.likelihood.noise_covar.noise

    # -- prior / likelihood --------------------------------------------------

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    def train_covariance(self):
        """Dense ``c R + w I + alpha I`` on the training inputs (autograd-enabled)."""
        x = self.train_inputs[0]
        signal = self.covar_module(x).to_dense()
        n = signal.shape[-1]
        w = self.likelihood.second_noise_covar.noise.reshape(())
        eye = torch.eye(n, dtype=signal.dtype)
        return signal + w * eye + torch.diag(self.training_jitter())

    def _cholesky(self, covariance):
        factor, info = torch.linalg.cholesky_ex(covariance)
        if int(info) != 0:
            raise NotPositiveDefiniteError(
                "Training covariance is not positive definite (no jitter is added, as in sklearn)."
            )
        return factor

    def exact_marginal_log_likelihood(self):
        """Sum over outputs of the exact log marginal likelihood (normalized targets)."""
        with exact_settings():
            covariance = self.train_covariance()
            factor = self._cholesky(covariance)
            targets = self.train_targets.T  # (n, T)
            solved = torch.cholesky_solve(targets, factor)
            n, n_outputs = targets.shape
            data_fit = -0.5 * (targets * solved).sum()
            complexity = -n_outputs * torch.log(torch.diagonal(factor)).sum()
            constant = -n_outputs * n / 2.0 * LOG_2PI
            return data_fit + complexity + constant

    # -- posterior -----------------------------------------------------------

    def _cache(self):
        if self._prediction_cache is None:
            with torch.no_grad(), exact_settings():
                factor = self._cholesky(self.train_covariance())
                weights = torch.cholesky_solve(self.train_targets.T, factor)  # K^{-1} Y
            self._prediction_cache = (factor, weights)
        return self._prediction_cache

    def latent_moments(self, x):
        """Exact latent posterior mean ``(n*, T)`` and shared variance ``(n*,)``."""
        x = torch.as_tensor(x, dtype=DTYPE)
        factor, weights = self._cache()
        with torch.no_grad(), exact_settings():
            cross = self.covar_module(x, self.train_inputs[0]).to_dense()  # (n*, n)
            mean = cross @ weights
            v = torch.linalg.solve_triangular(factor, cross.T, upper=False)  # (n, n*)
            prior_diag = self.covar_module(x, diag=True)
            variance = prior_diag - (v * v).sum(dim=0)
        return mean, variance, v

    def __call__(self, *args, **kwargs):
        if self.training:
            return super().__call__(*args, **kwargs)
        return self.latent_posterior(args[0])

    def latent_posterior(self, x):
        """Latent ``p(f* | y)`` as a batch MVN (batch ``T``, event ``n*``)."""
        x = torch.as_tensor(x, dtype=DTYPE)
        mean, _, v = self.latent_moments(x)
        with torch.no_grad():
            prior = self.covar_module(x)
            correction = MatmulLinearOperator(
                DenseLinearOperator(-v.T.contiguous()), DenseLinearOperator(v.contiguous())
            )
            covariance = prior + correction
        return gpytorch.distributions.MultivariateNormal(mean.T.contiguous(), covariance)

    def predictive(self, x):
        """Predictive ``p(y* | y)``: latent posterior plus learned noise ``w`` only.

        Equivalent to ``likelihood(model(x))`` for test sets whose size differs
        from the training set (GPyTorch then drops the fixed training jitter).
        Built explicitly so that ``alpha`` is never added at test points, even
        when ``n* == n``. (Passing ``noise=`` to the likelihood would also
        override the learned noise ``w`` and must not be used.)
        """
        latent = self.latent_posterior(x)
        with torch.no_grad():
            noise = self.likelihood.second_noise_covar(shape=latent.mean.shape)
        return gpytorch.distributions.MultivariateNormal(
            latent.mean, latent.lazy_covariance_matrix + noise
        )

    def learned_noise(self):
        return float(self.likelihood.second_noise_covar.noise.detach().reshape(()))


# ---------------------------------------------------------------------------
# DSSE wrapper with the DSSEGaussianProcess interface
# ---------------------------------------------------------------------------


def handle_zeros_in_scale(scale):
    """sklearn ``_handle_zeros_in_scale`` for 1-D arrays (std < 10*eps -> 1)."""
    scale = np.asarray(scale, dtype=float).copy()
    scale[scale < 10 * np.finfo(scale.dtype).eps] = 1.0
    return scale


class GPyTorchDSSEGaussianProcess:
    """One fitted shared-kernel multi-output GP (GPyTorch backend).

    Public interface matches ``dsse.DSSEGaussianProcess``: ``fit(X, Y)``,
    ``predict(X) -> (mean_df, std_df)`` (predictive std, physical units) and
    ``kernel_summary()``. Additional methods expose the latent/predictive
    distributions, the optimization log and checkpointing.
    """

    backend = "gpytorch"

    def __init__(self, kernel_spec=DEFAULT_KERNEL_SPEC, alpha=GPR_ALPHA, target_label="voltage", verbose=True):
        self.kernel_spec = kernel_spec
        self.alpha = float(alpha)
        self.target_label = str(target_label)
        self.verbose = bool(verbose)
        self.scaler = StandardScaler()
        self.model = None
        self.target_columns = None
        self.input_columns = None
        self.y_train_mean_ = None
        self.y_train_std_ = None
        self.log_marginal_likelihood_value_ = None
        self.optimization_log = []
        self.optimizer_result = None
        self.hyperparameters_source = None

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
        self.y_train_std_ = handle_zeros_in_scale(np.std(y, axis=0))
        y_normalized = (y - self.y_train_mean_) / self.y_train_std_
        likelihood = make_likelihood(len(X_scaled), self.kernel_spec, self.alpha)
        self.model = SharedKernelGP(X_scaled, y_normalized, likelihood, self.kernel_spec)
        return X_scaled, y_normalized

    def fit(self, X, Y, hyperparameters=None, theta=None):
        """Fit on training rows only.

        ``hyperparameters`` (dict with ``constant_value``, ``length_scale``,
        ``noise_level``) or ``theta`` (``[log c, log l, log w]``, sklearn's
        ``kernel_.theta``) fixes the kernel instead of optimizing it; used by the
        fixed-hyperparameter equivalence test.
        """
        if hyperparameters is not None and theta is not None:
            raise ValueError("Pass either hyperparameters or theta, not both.")
        X_scaled, _ = self._prepare(X, Y)
        if self.verbose:
            print(
                f"\nTraining one season-specific multi-output GPyTorch GP "
                f"({self.target_label}) on all training samples"
            )
        if hyperparameters is not None or theta is not None:
            if theta is not None:
                self.model.set_theta(theta)
            else:
                self.model.set_hyperparameters(
                    hyperparameters["constant_value"],
                    hyperparameters["length_scale"],
                    hyperparameters["noise_level"],
                )
            self.hyperparameters_source = "fixed"
            self.optimization_log = []
            self.optimizer_result = None
        else:
            self._optimize()
            self.hyperparameters_source = "lbfgsb_log_marginal_likelihood"
        self.model.eval()
        self.model.likelihood.eval()
        with torch.no_grad():
            self.log_marginal_likelihood_value_ = float(self.model.exact_marginal_log_likelihood())
        self.model._cache()
        if self.verbose:
            print(
                f"  fitted one GPyTorch GP: {X_scaled.shape[1]} inputs → "
                f"{len(self.target_columns)} {self.target_label} outputs"
            )
        return self

    def _optimize(self):
        model = self.model
        model.train()
        model.likelihood.train()
        parameters = model._raw_parameters()
        log = []
        state = {"iteration": 0}

        def objective(theta):
            model.set_theta(theta)
            for parameter in parameters:
                parameter.grad = None
            try:
                lml = model.exact_marginal_log_likelihood()
            except NotPositiveDefiniteError:
                log.append(self._log_row(state["iteration"], theta, -np.inf, None, accepted=False))
                return np.inf, np.zeros_like(theta)
            (-lml).backward()
            gradient = np.array([float(p.grad.reshape(-1)[0]) for p in parameters])
            value = float(lml.detach())
            log.append(self._log_row(state["iteration"], theta, value, -gradient, accepted=False))
            return -value, gradient

        def callback(theta):
            state["iteration"] += 1
            # Mark the latest evaluation at the accepted iterate.
            for row in reversed(log):
                if np.allclose([row["log_constant_value"], row["log_length_scale"], row["log_noise_level"]], theta, rtol=0, atol=0):
                    row["accepted_iterate"] = True
                    row["lbfgsb_iteration"] = state["iteration"]
                    break

        result = scipy.optimize.minimize(
            objective,
            self.kernel_spec.initial_theta(),
            method="L-BFGS-B",
            jac=True,
            bounds=self.kernel_spec.log_bounds(),
            callback=callback,
        )
        if not result.success:
            warnings.warn(
                f"L-BFGS-B did not report convergence: {result.message}", RuntimeWarning
            )
        model.set_theta(result.x)
        self.optimizer_result = {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "n_iterations": int(result.nit),
            "n_function_evaluations": int(result.nfev),
            "final_negative_lml": float(result.fun),
        }
        self.optimization_log = log

    @staticmethod
    def _log_row(iteration, theta, lml, gradient, accepted):
        theta = np.asarray(theta, dtype=float)
        row = {
            "evaluation": None,
            "lbfgsb_iteration": iteration,
            "accepted_iterate": accepted,
            "log_constant_value": float(theta[0]),
            "log_length_scale": float(theta[1]),
            "log_noise_level": float(theta[2]),
            "constant_value": float(np.exp(theta[0])),
            "length_scale": float(np.exp(theta[1])),
            "noise_level": float(np.exp(theta[2])),
            "log_marginal_likelihood": float(lml),
        }
        if gradient is None:
            row.update({"grad_log_constant_value": np.nan, "grad_log_length_scale": np.nan, "grad_log_noise_level": np.nan})
        else:
            row.update(
                {
                    "grad_log_constant_value": float(gradient[0]),
                    "grad_log_length_scale": float(gradient[1]),
                    "grad_log_noise_level": float(gradient[2]),
                }
            )
        return row

    def optimization_frame(self):
        frame = pd.DataFrame(self.optimization_log)
        if not frame.empty:
            frame["evaluation"] = np.arange(1, len(frame) + 1)
        return frame

    # -- prediction ------------------------------------------------------------

    def _check_fitted(self):
        if self.model is None or self.target_columns is None:
            raise RuntimeError("Call fit() before predict().")

    def transform_inputs(self, X):
        return self.scaler.transform(X)

    def predict_normalized(self, X):
        """Normalized latent mean ``(n*, T)``, latent and predictive variance ``(n*,)``."""
        self._check_fitted()
        mean, latent_variance, _ = self.model.latent_moments(self.transform_inputs(X))
        predictive_variance = latent_variance + self.model.learned_noise()
        return (
            mean.numpy(),
            np.clip(latent_variance.numpy(), 0.0, None),
            np.clip(predictive_variance.numpy(), 0.0, None),
        )

    def predict(self, X, return_latent=False):
        """Predictive mean/std in physical units (std includes the learned noise ``w``).

        With ``return_latent=True`` the latent standard deviation (without ``w``)
        is returned instead; the mean is identical.
        """
        mean, latent_variance, predictive_variance = self.predict_normalized(X)
        variance = latent_variance if return_latent else predictive_variance
        mean = self.y_train_std_ * mean + self.y_train_mean_
        std = np.sqrt(np.outer(variance, self.y_train_std_**2))
        index = X.index if hasattr(X, "index") else None
        return (
            pd.DataFrame(mean, index=index, columns=self.target_columns),
            pd.DataFrame(std, index=index, columns=self.target_columns),
        )

    def distributions(self, X):
        """GPyTorch ``(latent, predictive)`` distributions in normalized units."""
        self._check_fitted()
        x = self.transform_inputs(X)
        return self.model.latent_posterior(x), self.model.predictive(x)

    # -- kernel access ---------------------------------------------------------

    def hyperparameters(self):
        return self.model.hyperparameters()

    def signal_covariance(self, XA_scaled, XB_scaled=None):
        """``c * RBF`` signal covariance between already scaled input rows."""
        xa = torch.as_tensor(np.asarray(XA_scaled, dtype=float), dtype=DTYPE)
        xb = xa if XB_scaled is None else torch.as_tensor(np.asarray(XB_scaled, dtype=float), dtype=DTYPE)
        with torch.no_grad(), exact_settings():
            return self.model.covar_module(xa, xb).to_dense().numpy()

    def kernel_string(self):
        h = self.hyperparameters()
        return (
            f"ScaleKernel(c={h['constant_value']:.6g}) * RBFKernel(l={h['length_scale']:.6g}) "
            f"+ learned noise w={h['noise_level']:.6g} (+ train jitter alpha={self.alpha:.1e})"
        )

    def signal_kernel_string(self):
        h = self.hyperparameters()
        return f"ScaleKernel(c={h['constant_value']:.6g}) * RBFKernel(l={h['length_scale']:.6g})"

    def bound_flags(self, rtol=1e-5):
        """Which hyperparameters lie (numerically) on their box bounds."""
        h = self.hyperparameters()
        spec = self.kernel_spec
        bounds = {
            "constant_value": spec.constant_value_bounds,
            "length_scale": spec.length_scale_bounds,
            "noise_level": spec.noise_level_bounds,
        }
        flags = {}
        for name, (low, high) in bounds.items():
            value = h[name]
            if abs(math.log(value) - math.log(low)) <= rtol:
                flags[name] = "lower"
            elif abs(math.log(value) - math.log(high)) <= rtol:
                flags[name] = "upper"
            else:
                flags[name] = ""
        return flags

    def kernel_summary(self):
        if self.model is None:
            return pd.DataFrame()
        h = self.hyperparameters()
        flags = self.bound_flags()
        row = {
            "model_type": "single_multioutput_gpr",
            "backend": self.backend,
            "n_outputs": len(self.target_columns),
            "optimized_kernel": self.kernel_string(),
            "constant_value": h["constant_value"],
            "rbf_length_scale": h["length_scale"],
            "white_noise_level": h["noise_level"],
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
        return pd.DataFrame([row])

    # -- checkpointing ---------------------------------------------------------

    def checkpoint(self):
        self._check_fitted()
        return {
            "format": CHECKPOINT_FORMAT,
            "model_type": MODEL_TYPE,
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
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "scaler_var": self.scaler.var_.tolist(),
            "scaler_n_samples_seen": int(self.scaler.n_samples_seen_),
            "y_train_mean": self.y_train_mean_.tolist(),
            "y_train_std": self.y_train_std_.tolist(),
            "train_x_scaled": self.model.train_inputs[0].detach().clone(),
            "train_y_normalized": self.model.train_targets.T.detach().clone(),
            "state_dict": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
            "versions": {
                "torch": torch.__version__,
                "gpytorch": gpytorch.__version__,
                "linear_operator": linear_operator.__version__,
            },
        }

    def save(self, path):
        torch.save(self.checkpoint(), path)

    @classmethod
    def load(cls, path, verbose=False):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != CHECKPOINT_FORMAT:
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
        train_x = payload["train_x_scaled"]
        likelihood = make_likelihood(train_x.shape[0], spec, obj.alpha)
        obj.model = SharedKernelGP(train_x, payload["train_y_normalized"], likelihood, spec)
        obj.model.load_state_dict(payload["state_dict"])
        obj.model._prediction_cache = None
        obj.model.eval()
        obj.model.likelihood.eval()
        obj.log_marginal_likelihood_value_ = payload["log_marginal_likelihood"]
        obj.optimizer_result = payload.get("optimizer_result")
        obj.hyperparameters_source = payload.get("hyperparameters_source")
        if not np.allclose(obj.model.theta(), payload["theta"], rtol=0, atol=0):
            raise RuntimeError("Checkpoint hyperparameters were not restored exactly.")
        return obj
