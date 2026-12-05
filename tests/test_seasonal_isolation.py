"""Four-season experiment: separation of development and test data, freeze and commit order."""

import ast
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gpr_calibration.config import REPO_ROOT, SEASON_DAY_RANGES
from gpr_calibration.heteroscedastic.seasonal import data, development, freeze, isolation, paths, protocol
from gpr_calibration.timeline import calibration_split

SEASONAL = Path(__file__).resolve().parents[1] / "src" / "gpr_calibration" / "heteroscedastic" / "seasonal"
DEVELOPMENT_MODULES = ("development.py", "selection.py", "protocol.py", "penalty_study.py")


@pytest.fixture(autouse=True)
def locked():
    isolation.lock()
    yield
    isolation.lock()


def season_days(season):
    return sorted(d for lo, hi in SEASON_DAY_RANGES[season] for d in range(lo, hi + 1))


FAKE_VERIFICATION = {"verified": True, "seasons": list(protocol.SEASONS), "freeze_commit": "fake"}


# ---------------------------------------------------------------------------
# split and request checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("season", protocol.SEASONS)
def test_development_split_contains_no_test_day(season):
    split = isolation.development_split(season)
    full = calibration_split(season)
    assert len(split["training_days"]) == 25 and len(split["variance_model_days"]) == 5
    assert not set(split["training_days"]) & set(split["variance_model_days"])
    assert not set(split["development_days"]) & set(full["test_days"])
    assert "test_days" not in split
    assert set(split["development_days"]) | set(full["test_days"]) == set(season_days(season))


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_development_request_with_a_test_day_is_refused(season):
    test_day = calibration_split(season)["test_days"][0]
    with pytest.raises(isolation.TestDataAccessError):
        isolation.check_request(season, [test_day], "development")
    dev = isolation.development_split(season)["development_days"]
    assert isolation.check_request(season, dev, "development") == dev


def test_test_data_are_locked_without_a_verified_freeze():
    for season in protocol.SEASONS:
        with pytest.raises(isolation.TestDataAccessError):
            isolation.check_request(season, calibration_split(season)["test_days"][:1], "test")
        with pytest.raises(isolation.TestDataAccessError):
            isolation.test_days(season)


@pytest.mark.parametrize("record", [None, {}, {"verified": False, "seasons": list(protocol.SEASONS)},
                                    {"verified": True, "seasons": ["winter"]}, {"verified": "yes"}])
def test_unlock_requires_a_complete_verified_record(record):
    with pytest.raises(isolation.TestDataAccessError):
        isolation.unlock_test_data(record)


def test_unlock_is_impossible_inside_the_development_phase():
    with isolation.development_phase():
        with pytest.raises(isolation.TestDataAccessError):
            isolation.unlock_test_data(FAKE_VERIFICATION)
    isolation.unlock_test_data(FAKE_VERIFICATION)
    with isolation.development_phase():
        with pytest.raises(isolation.TestDataAccessError):
            isolation.check_request("spring", calibration_split("spring")["test_days"][:1], "test")
    # the unlocked state is restored after the context and only test days are allowed
    days = calibration_split("spring")["test_days"]
    assert isolation.check_request("spring", days, "test") == sorted(days)
    with pytest.raises(isolation.TestDataAccessError):
        isolation.check_request("spring", isolation.development_split("spring")["training_days"][:1], "test")
    isolation.lock()
    with pytest.raises(isolation.TestDataAccessError):
        isolation.test_days("spring")


def test_power_flow_checks_the_request_before_doing_anything():
    """``run_powerflow`` refuses before touching the network (``net=None`` would fail otherwise)."""
    test_day = calibration_split("summer")["test_days"][0]
    with pytest.raises(isolation.TestDataAccessError):
        data.run_powerflow(None, "summer", [test_day], "development")
    with pytest.raises(isolation.TestDataAccessError):
        data.run_powerflow(None, "summer", [test_day], "test")


def test_season_context_requests_only_the_given_development_days():
    requested = []

    class Stop(Exception):
        pass

    def fake_powerflow(net, season, days, role, log=print):
        requested.append((season, list(days), role))
        raise Stop

    split = isolation.development_split("autumn")
    with pytest.raises(Stop):
        data.season_context("autumn", "development", {"train": split["training_days"],
                                                      "variance_model": split["variance_model_days"]},
                            log=lambda *a: None, powerflow=fake_powerflow)
    assert requested == [("autumn", split["development_days"], "development")]
    test_day = calibration_split("autumn")["test_days"][0]
    requested.clear()
    with pytest.raises(isolation.TestDataAccessError):
        data.season_context("autumn", "development", {"train": [test_day]}, log=lambda *a: None,
                            powerflow=fake_powerflow)
    assert requested == []


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_development_phase_requests_development_days_only(season, monkeypatch, tmp_path):
    calls = []

    class Stop(Exception):
        pass

    def fake_context(season_, role, days_by_name, log=print, powerflow=None):
        calls.append((season_, role, {k: list(v) for k, v in days_by_name.items()}, isolation.current_phase()))
        raise Stop

    monkeypatch.setattr(development.data, "season_context", fake_context)
    monkeypatch.setattr(development.paths, "development_directory",
                        lambda s, root=None: tmp_path / s)
    with pytest.raises(Stop):
        development.run(season, log=lambda *a: None)
    split = isolation.development_split(season)
    assert calls == [(season, "development", {"train": split["training_days"],
                                              "variance_model": split["variance_model_days"]}, "development")]
    assert isolation.current_phase() is None  # the context is left even on failure


# ---------------------------------------------------------------------------
# static checks of the development code
# ---------------------------------------------------------------------------

FORBIDDEN_NAMES = {"test_days", "unlock_test_data", "evaluation_directory", "TEST_NOISE_SEED", "load_stage",
                   "stage_directory", "evaluation_phase", "verify_freeze"}
FORBIDDEN_STRINGS = ("test", "heteroscedastic/winter", "evaluation")


@pytest.mark.parametrize("module", DEVELOPMENT_MODULES)
def test_development_modules_do_not_reference_test_data_or_earlier_results(module):
    tree = ast.parse((SEASONAL / module).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_NAMES, (module, node.id)
        if isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_NAMES, (module, node.attr)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not set(names) & (FORBIDDEN_NAMES | {"freeze", "frozen"}), (module, names)


@pytest.mark.parametrize("module", ("development.py", "selection.py"))
def test_development_code_uses_no_test_role_or_earlier_result_path(module):
    tree = ast.parse((SEASONAL / module).read_text(encoding="utf-8"))
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            assert node.value not in FORBIDDEN_STRINGS, (module, node.value)
            assert "heteroscedastic/winter" not in node.value and "results/heteroscedastic" not in node.value


def test_development_phase_reads_only_its_own_paths():
    source = (SEASONAL / "development.py").read_text(encoding="utf-8")
    assert "RESULTS_ROOT" not in source and "OUTPUT_ROOT" not in source
    assert "read_parquet" not in source and "read_csv" not in source and "load(" not in source.replace("json.load", "")


# ---------------------------------------------------------------------------
# development artifacts (present once the development phase has run)
# ---------------------------------------------------------------------------

def _frozen(season):
    path = paths.development_directory(season) / "frozen_models.json"
    if not path.exists():
        pytest.skip(f"{season}: development phase not run")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_development_artifacts_contain_development_days_only(season):
    frozen = _frozen(season)
    directory = paths.development_directory(season)
    split = isolation.development_split(season)
    assert frozen["training_days"] == split["training_days"]
    assert frozen["variance_model_days"] == split["variance_model_days"]
    manifest = json.loads((directory / "development_manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_data_read"] is False and manifest["data_roles_read"] == ["train", "variance_model"]
    pred = pd.read_parquet(directory / "variance_model_day_predictions.parquet", columns=["day_of_year"])
    assert set(pred["day_of_year"]) == set(split["variance_model_days"])
    feats = pd.read_parquet(directory / "variance_model_day_features.parquet", columns=["day_of_year"])
    assert set(feats["day_of_year"]) == set(split["variance_model_days"])
    days = pd.read_csv(directory / "development_days.csv")
    assert set(days["day_of_year"]) == set(split["development_days"])
    test = set(calibration_split(season)["test_days"])
    per_day = pd.read_csv(directory / "selection" / "cv_per_day.csv")
    assert set(per_day["held_out_day"]) == set(split["variance_model_days"]) and not set(per_day["held_out_day"]) & test


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_stratum_thresholds_come_from_development_steps(season):
    frozen = _frozen(season)
    conditions = pd.read_parquet(paths.development_directory(season) / "development_operating_conditions.parquet")
    thresholds = frozen["stratum_thresholds"]
    assert thresholds["n_steps"] == len(conditions)
    n_days = len(isolation.development_split(season)["development_days"])
    assert len(conditions) in range(96 * n_days - 4, 96 * n_days + 5)  # DST days
    np.testing.assert_allclose(thresholds["load_tertile_bounds_mw"],
                               np.quantile(conditions["true_total_load_mw"], [1 / 3, 2 / 3]))


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_development_power_flow_cache_has_no_test_day(season):
    meta = paths.cache_directory(season, "development") / "powerflow.json"
    if not meta.exists():
        pytest.skip("cache not present (outputs/ is not versioned)")
    expected = json.loads(meta.read_text(encoding="utf-8"))["expected"]
    assert expected["role"] == "development"
    assert not set(expected["days"]) & set(calibration_split(season)["test_days"])


@pytest.mark.parametrize("season", protocol.SEASONS)
def test_frozen_models_use_the_current_protocol(season):
    assert _frozen(season)["protocol_hash"] == protocol.protocol_hash()


# ---------------------------------------------------------------------------
# freeze and commit order
# ---------------------------------------------------------------------------

def _git(*args):
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)


def test_freeze_record_verifies_and_precedes_every_evaluation_result():
    record_path = paths.freeze_record_path()
    evaluation_files = sorted(paths.results_root().glob("*/evaluation/**/*"))
    if not record_path.exists():
        assert not evaluation_files, "evaluation results exist without a freeze record"
        pytest.skip("not frozen yet")
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("no git repository")
    verification = freeze.verify_freeze()
    assert verification["verified"] and sorted(verification["seasons"]) == sorted(protocol.SEASONS)
    freeze_commit = verification["freeze_commit"]
    for path in evaluation_files:
        if not path.is_file():
            continue
        rel = str(path.relative_to(REPO_ROOT))
        added = _git("log", "--diff-filter=A", "--format=%H", "--", rel).stdout.split()
        for commit in added:
            assert commit != freeze_commit
            assert _git("merge-base", "--is-ancestor", freeze_commit, commit).returncode == 0, rel


def test_evaluation_pathspecs_match_files_inside_the_evaluation_directories(tmp_path):
    """Regression: the glob ``<root>/*/evaluation`` matches no file inside the directory."""
    specs = freeze.evaluation_pathspecs()
    root = paths.results_root().relative_to(REPO_ROOT)
    inside = [root / "spring" / "evaluation" / "summary.json", root / "winter" / "evaluation" / "figures" / "a.png",
              root / "overall" / "primary_endpoint.csv"]
    outside = [root / "spring" / "development" / "frozen_models.json", root / "FREEZE.json"]

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              capture_output=True, text=True, check=True).stdout

    git("init", "-q")
    for i, rel in enumerate(inside + outside):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(str(i))
        git("add", str(rel))
        git("commit", "-qm", str(rel))
    matched = git("log", "--diff-filter=A", "--format=%s", "--", *specs).split()
    assert sorted(matched) == sorted(str(p) for p in inside)


def test_evaluation_refuses_to_run_without_a_verified_freeze(monkeypatch):
    evaluation_phase = pytest.importorskip("gpr_calibration.heteroscedastic.seasonal.evaluation_phase")

    def refuse():
        raise freeze.FreezeError("not frozen")

    calls = []
    monkeypatch.setattr(evaluation_phase.freeze, "verify_freeze", refuse)
    monkeypatch.setattr(evaluation_phase.data, "run_powerflow", lambda *a, **k: calls.append(a))
    with pytest.raises(freeze.FreezeError):
        evaluation_phase.run(protocol.SEASONS)
    assert calls == []
    with pytest.raises(isolation.TestDataAccessError):
        isolation.test_days("winter")
