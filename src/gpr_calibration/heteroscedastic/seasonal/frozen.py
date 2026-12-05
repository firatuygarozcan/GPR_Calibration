"""Rebuild the frozen residual-variance models from ``frozen_models.json`` (no refitting).

The evaluation phase uses only these functions to obtain w_i(x): every
learned parameter (intercepts, slopes, feature centre/scale and clipping
range) is read from the committed file, so the test predictions cannot depend
on anything fitted after the freeze.
"""

from __future__ import annotations

import json
import math

import numpy as np

from .. import variance_model as vm
from . import paths


def _float(value):
    return math.inf if value == "inf" else float(value)


def load(season, root=None):
    path = paths.development_directory(season) if root is None else paths.development_directory(season, root)
    with open(path / "frozen_models.json", encoding="utf-8") as file:
        return json.load(file)


def spec_from_record(spec):
    return vm.VarianceSpec(tuple(spec["features"]), spec["structure"], _float(spec["lam_int"]),
                           _float(spec["lam_shared"]), _float(spec["lam_dev"]), bool(spec["clip"]))


def rebuild(record):
    """``ResidualVarianceModel`` with the frozen parameters (``fit`` is never called)."""
    spec = spec_from_record(record["spec"])
    model = vm.ResidualVarianceModel(spec)
    model.c = np.asarray(record["intercept_c"], float)
    k = len(spec.features)
    B = model.c.size
    model.gamma = np.asarray(record["gamma"], float) if len(record["gamma"]) else np.zeros(k)
    model.delta = np.asarray(record["delta"], float).reshape(B, k) if len(record["delta"]) else np.zeros((B, k))
    transform = record.get("feature_transform")
    if transform is not None:
        model.transform = vm.FeatureTransform(tuple(transform["names"]))
        model.transform.center = np.asarray(transform["center"], float).reshape(B, k)
        model.transform.scale = np.asarray(transform["scale"], float).reshape(k)
        model.transform.low = np.asarray(transform["low"], float).reshape(B, k)
        model.transform.high = np.asarray(transform["high"], float).reshape(B, k)
    model.result = dict(record.get("optimizer", {}))
    return model


def residual_variance(record, w0, operating, v_lat):
    """Frozen w_i(x) (p.u.^2) for the rows of ``operating`` / ``v_lat``; returns (w, log multiplier, clipped)."""
    model = rebuild(record)
    Z = vm.feature_tensor(model.spec.features, operating, v_lat)
    log_m = model.log_multiplier(Z)
    w = np.asarray(w0, float)[None, :] * np.exp(log_m)
    clipped = model.transform.clipped_fraction(Z) if model.transform is not None else np.zeros(0)
    return w, log_m, clipped
