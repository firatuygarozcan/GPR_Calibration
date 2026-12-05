"""Result and cache locations of the four-season experiment (separate from every earlier experiment)."""

from __future__ import annotations

from pathlib import Path

from ...config import NETWORK, OUTPUT_ROOT, RESULTS_ROOT
from ...ground_truth import safe_name

EXPERIMENT = "heteroscedastic_seasonal"


def results_root(root=RESULTS_ROOT):
    return Path(root) / EXPERIMENT


def protocol_directory(root=RESULTS_ROOT):
    return results_root(root) / "protocol"


def development_directory(season, root=RESULTS_ROOT):
    return results_root(root) / season / "development"


def evaluation_directory(season, root=RESULTS_ROOT):
    return results_root(root) / season / "evaluation"


def overall_directory(root=RESULTS_ROOT):
    return results_root(root) / "overall"


def freeze_record_path(root=RESULTS_ROOT):
    return results_root(root) / "FREEZE.json"


def cache_directory(season, role):
    """Per-season, per-role caches (git-ignored). ``role`` is ``development`` or ``test``."""
    if role not in ("development", "test"):
        raise ValueError(role)
    return OUTPUT_ROOT / safe_name(NETWORK) / EXPERIMENT / season / role
