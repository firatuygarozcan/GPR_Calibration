"""Freeze record of the four seasonal variance models, and its verification.

Workflow (enforced by ``verify_freeze``):

1. ``develop`` for all four seasons writes ``<season>/development/frozen_models.json``.
2. These files are committed.
3. ``freeze`` writes ``FREEZE.json``: SHA-256 of every frozen file, of the
   selection/model code and of the protocol, plus the commit that holds the
   frozen files. ``FREEZE.json`` is committed (and pushed).
4. ``evaluate`` calls ``verify_freeze``; it unlocks the test data only if
   FREEZE.json and every frozen file are tracked, unmodified relative to HEAD,
   hash-identical to the record, the protocol and code hashes match, the
   freeze commit is an ancestor of HEAD and no evaluation result was committed
   before it.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ...config import REPO_ROOT
from ...provenance import file_sha256, write_json
from . import paths, protocol

PACKAGE = REPO_ROOT / "src" / "gpr_calibration"
CODE_FILES = (
    "heteroscedastic/seasonal/protocol.py",
    "heteroscedastic/seasonal/selection.py",
    "heteroscedastic/seasonal/development.py",
    "heteroscedastic/seasonal/data.py",
    "heteroscedastic/seasonal/isolation.py",
    "heteroscedastic/seasonal/frozen.py",
    "heteroscedastic/seasonal/freeze.py",
    "heteroscedastic/variance_model.py",
    "heteroscedastic/zero_injection.py",
    "heteroscedastic/gp_stage.py",
    "models/per_output_noise.py",
    "models/shared_kernel.py",
    "pipeline.py",
    "dataset.py",
    "timeline.py",
    "config.py",
)


class FreezeError(RuntimeError):
    pass


def _git(*args, check=True):
    result = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise FreezeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def _relative(path):
    return str(Path(path).resolve().relative_to(REPO_ROOT))


def _tracked_and_clean(path):
    rel = _relative(path)
    if _git("ls-files", "--error-unmatch", rel, check=False).returncode != 0:
        raise FreezeError(f"{rel} is not committed.")
    if _git("diff", "--quiet", "HEAD", "--", rel, check=False).returncode != 0:
        raise FreezeError(f"{rel} differs from the committed version.")
    return rel


def evaluation_pathspecs(results_root=None):
    """Git pathspecs of every evaluation output (files inside ``<season>/evaluation/`` and ``overall/``).

    A glob pathspec must match the whole file path: ``.../*/evaluation`` alone matches no file inside the
    directory, hence the trailing ``/*`` (``*`` also matches ``/`` in git's default glob mode).
    """
    base = _relative(paths.results_root() if results_root is None else results_root)
    return (f"{base}/*/evaluation/*", f"{base}/overall/*")


def frozen_files():
    return {season: paths.development_directory(season) / "frozen_models.json" for season in protocol.SEASONS}


def code_hashes():
    return {name: file_sha256(PACKAGE / name) for name in CODE_FILES}


def write_freeze_record():
    """Write FREEZE.json (the frozen files must already be committed and unchanged)."""
    record = {"protocol_version": protocol.PROTOCOL_VERSION, "protocol_hash": protocol.protocol_hash(),
              "seasons": {}, "code_sha256": code_hashes(),
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for season, path in frozen_files().items():
        if not path.exists():
            raise FreezeError(f"{season}: {path} is missing; run the development phase first.")
        rel = _tracked_and_clean(path)
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["protocol_hash"] != protocol.protocol_hash():
            raise FreezeError(f"{season}: frozen with a different protocol.")
        commit = _git("log", "-1", "--format=%H", "--", rel).stdout.strip()
        record["seasons"][season] = {
            "frozen_models": rel, "sha256": file_sha256(path), "committed_in": commit,
            "B": frozen["selection_summary"]["B_label"], "D1": frozen["selection_summary"]["D1_label"],
        }
    for rel in record["code_sha256"]:
        _tracked_and_clean(PACKAGE / rel)
    write_json(paths.freeze_record_path(), record)
    return record


def verify_freeze():
    """Verification record for ``isolation.unlock_test_data`` (raises ``FreezeError`` otherwise)."""
    path = paths.freeze_record_path()
    if not path.exists():
        raise FreezeError("FREEZE.json is missing.")
    rel_record = _tracked_and_clean(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["protocol_hash"] != protocol.protocol_hash():
        raise FreezeError("The protocol differs from the frozen protocol.")
    if sorted(record["seasons"]) != sorted(protocol.SEASONS):
        raise FreezeError("The freeze record does not cover all four seasons.")
    for season, entry in record["seasons"].items():
        frozen_path = REPO_ROOT / entry["frozen_models"]
        _tracked_and_clean(frozen_path)
        if file_sha256(frozen_path) != entry["sha256"]:
            raise FreezeError(f"{season}: frozen models changed after the freeze.")
    current = code_hashes()
    changed = [name for name, digest in record["code_sha256"].items() if current.get(name) != digest]
    if changed:
        raise FreezeError(f"Model/selection code changed after the freeze: {changed}")
    freeze_commit = _git("log", "--diff-filter=A", "-1", "--format=%H", "--", rel_record).stdout.strip()
    if not freeze_commit:
        raise FreezeError("No commit adds FREEZE.json.")
    if _git("merge-base", "--is-ancestor", freeze_commit, "HEAD", check=False).returncode != 0:
        raise FreezeError("The freeze commit is not an ancestor of HEAD.")
    # no evaluation result may have been committed before (or together with) the freeze
    added = _git("log", "--diff-filter=A", "--format=%H", "--", *evaluation_pathspecs()).stdout.split()
    early = [c for c in added if c == freeze_commit or
             _git("merge-base", "--is-ancestor", c, freeze_commit, check=False).returncode == 0]
    if early:
        raise FreezeError(f"Evaluation results were committed before the freeze: {early}")
    return {"verified": True, "seasons": list(record["seasons"]), "freeze_commit": freeze_commit,
            "freeze_record_sha256": file_sha256(path)}
