"""Reference (null-model) predictors for voltage magnitude and angle targets.

Both baselines are fitted on the season's training rows only and expose the
``fit(X, Y) / predict(X) -> (mean_df, std_df)`` interface of the GP wrappers.

* ``BusMeanBaseline``: constant prediction per output = training mean; the
  probabilistic version uses the training standard deviation (ddof=0) as a
  homoskedastic Gaussian std.
* ``RidgeBaseline``: ``RidgeCV`` on the same standardized inputs as the GP
  (``StandardScaler`` fitted on training rows). Targets are standardized with
  training statistics so that one regularization strength is chosen for all
  outputs of a quantity. The candidate alphas are scored with grouped K-fold
  cross-validation over *training days* only (rows of one day never appear in
  both folds), so the selection never sees test data. The probabilistic version
  uses the per-output standard deviation of the in-sample training residuals
  (homoskedastic Gaussian).

A "zero angle" baseline is intentionally not provided: on offset-containing
angles it is meaningless, and even after removing the offset it is not a
meaningful lower bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-6, 4, 21))
RIDGE_CV_FOLDS = 5


def _as_frame(Y, index):
    if isinstance(Y, pd.DataFrame):
        return Y
    return pd.DataFrame(np.asarray(Y, dtype=float), index=index)


class BusMeanBaseline:
    name = "bus_mean"
    description = "per-output training mean; std = per-output training std (ddof=0)"

    def __init__(self):
        self.target_columns = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X, Y, groups=None):
        Y = _as_frame(Y, X.index)
        values = Y.to_numpy(float)
        self.target_columns = list(Y.columns)
        self.mean_ = values.mean(axis=0)
        self.std_ = values.std(axis=0)
        return self

    def predict(self, X):
        n = len(X)
        mean = np.broadcast_to(self.mean_, (n, len(self.target_columns)))
        std = np.broadcast_to(self.std_, (n, len(self.target_columns)))
        return (
            pd.DataFrame(mean.copy(), index=X.index, columns=self.target_columns),
            pd.DataFrame(std.copy(), index=X.index, columns=self.target_columns),
        )

    def summary(self):
        return {"model": self.name}


class RidgeBaseline:
    name = "ridge"
    description = (
        "RidgeCV on StandardScaler inputs; alpha chosen by grouped K-fold CV over "
        "training days; std = per-output std of training residuals"
    )

    def __init__(self, alphas=RIDGE_ALPHAS, n_folds=RIDGE_CV_FOLDS):
        self.alphas = tuple(alphas)
        self.n_folds = int(n_folds)
        self.scaler = StandardScaler()
        self.model = None
        self.target_columns = None
        self.y_mean_ = None
        self.y_scale_ = None
        self.residual_std_ = None
        self.cv_splits_ = None

    def fit(self, X, Y, groups=None):
        """``groups`` are the training-day labels of the rows (required)."""
        if groups is None:
            raise ValueError("RidgeBaseline needs day groups for the grouped CV.")
        Y = _as_frame(Y, X.index)
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError("groups must align with X.")
        self.target_columns = list(Y.columns)
        X_scaled = self.scaler.fit_transform(X)
        y = Y.to_numpy(float)
        self.y_mean_ = y.mean(axis=0)
        scale = y.std(axis=0)
        scale[scale < 10 * np.finfo(float).eps] = 1.0
        self.y_scale_ = scale
        y_scaled = (y - self.y_mean_) / self.y_scale_
        n_folds = min(self.n_folds, len(np.unique(groups)))
        self.cv_splits_ = list(GroupKFold(n_splits=n_folds).split(X_scaled, y_scaled, groups))
        self.model = RidgeCV(
            alphas=self.alphas, cv=self.cv_splits_, scoring="neg_mean_squared_error"
        ).fit(X_scaled, y_scaled)
        fitted = self.model.predict(X_scaled) * self.y_scale_ + self.y_mean_
        self.residual_std_ = (y - fitted).std(axis=0)
        return self

    def predict(self, X):
        mean = self.model.predict(self.scaler.transform(X)) * self.y_scale_ + self.y_mean_
        std = np.broadcast_to(self.residual_std_, mean.shape)
        return (
            pd.DataFrame(mean, index=X.index, columns=self.target_columns),
            pd.DataFrame(std.copy(), index=X.index, columns=self.target_columns),
        )

    def summary(self):
        return {
            "model": self.name,
            "ridge_alpha": float(self.model.alpha_),
            "ridge_alpha_grid_min": float(min(self.alphas)),
            "ridge_alpha_grid_max": float(max(self.alphas)),
            "ridge_alpha_at_grid_bound": bool(
                self.model.alpha_ in (min(self.alphas), max(self.alphas))
            ),
            "ridge_cv_folds": len(self.cv_splits_),
            "ridge_cv_best_score_neg_mse_standardized": float(self.model.best_score_),
        }


BASELINES = {"bus_mean": BusMeanBaseline, "ridge": RidgeBaseline}


def make_baseline(name):
    return BASELINES[name]()
