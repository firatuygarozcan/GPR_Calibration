"""Code-level separation of development and test data.

* ``development_split`` exposes only the GP-training and variance-model days;
  the test days are not part of the returned object.
* Every ground-truth or dataset request passes ``check_request``: during the
  development phase a request that contains a test day raises
  ``TestDataAccessError``; a test-role request raises unless the test data
  were unlocked by a verified freeze (``unlock_test_data``).
* ``unlock_test_data`` accepts only the verification record produced by
  ``freeze.verify_freeze`` (frozen models of all seasons committed and
  unchanged in git).
"""

from __future__ import annotations

import contextlib

from ...timeline import calibration_split
from . import protocol


class TestDataAccessError(RuntimeError):
    """Raised when test data are requested before the frozen models are committed and verified."""


_STATE = {"phase": None, "unlocked": None}


def current_phase():
    return _STATE["phase"]


@contextlib.contextmanager
def development_phase():
    """Context of the development phase: test data cannot be unlocked inside it."""
    previous = dict(_STATE)
    _STATE.update(phase="development", unlocked=None)
    try:
        yield
    finally:
        _STATE.clear()
        _STATE.update(previous)


def development_split(season):
    """GP-training and variance-model days of a season (the test days are deliberately not returned)."""
    if season not in protocol.SEASONS:
        raise KeyError(season)
    split = calibration_split(season)
    return {
        "season": season,
        "training_days": list(split["training_days"]),
        "variance_model_days": list(split["calibration_days"]),
        "development_days": sorted(split["training_days"] + split["calibration_days"]),
        "calibration_day_rule": split["calibration_day_rule"],
    }


def _test_days(season):
    return set(calibration_split(season)["test_days"])


def check_request(season, days, role):
    """Validate a data request for ``role`` in {'development', 'test'}; returns the sorted day list."""
    days = sorted(int(d) for d in days)
    if role == "development":
        allowed = set(development_split(season)["development_days"])
        outside = [d for d in days if d not in allowed]
        if outside:
            raise TestDataAccessError(f"Development request for {season} contains non-development days {outside[:5]}.")
        return days
    if role == "test":
        if _STATE["phase"] == "development":
            raise TestDataAccessError("Test data requested inside the development phase.")
        unlocked = _STATE["unlocked"]
        if not unlocked or season not in unlocked.get("seasons", ()):
            raise TestDataAccessError(f"Test data of {season} are locked: no verified freeze record.")
        allowed = _test_days(season)
        outside = [d for d in days if d not in allowed]
        if outside:
            raise TestDataAccessError(f"Test request for {season} contains non-test days {outside[:5]}.")
        return days
    raise ValueError(role)


def unlock_test_data(verification):
    """Unlock test data with the record returned by ``freeze.verify_freeze``."""
    if _STATE["phase"] == "development":
        raise TestDataAccessError("Test data cannot be unlocked inside the development phase.")
    if not isinstance(verification, dict) or verification.get("verified") is not True:
        raise TestDataAccessError("Test data can only be unlocked by a verified freeze record.")
    if sorted(verification.get("seasons", ())) != sorted(protocol.SEASONS):
        raise TestDataAccessError("The freeze record must cover all four seasons.")
    _STATE["unlocked"] = {"seasons": tuple(verification["seasons"]), "freeze_commit": verification.get("freeze_commit")}
    _STATE["phase"] = "evaluation"
    return _STATE["unlocked"]


def test_days(season):
    """Test days of a season; only after ``unlock_test_data``."""
    check_request(season, [], "test")
    return sorted(_test_days(season))


def lock():
    """Reset to the locked state (used by tests)."""
    _STATE.update(phase=None, unlocked=None)
