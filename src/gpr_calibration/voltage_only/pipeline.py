"""Voltage-only normalization ablation, in stages.

diagnostics  training-only preprocessing diagnostics (before the protocol and before any fit).
train        verify and import Model A, fit B-E on the same 15 training days, training diagnostics, validation
             checks (literal p.u. equivalence, jitter, optimizer start, bounds, reload), frozen record.
evaluate     predict B-E on the 15 calibration days and the 61 test days, evaluate A-E on both.
report       figures and REPORT.md from the exported files.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..config import RESULTS_ROOT
from .artifacts import context
from .config import SEASON, results_directory


def run_diagnostics(season=SEASON, results_root=RESULTS_ROOT, log=print):
    from . import diagnostics

    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(log)
    scales = diagnostics.run(ctx, out, log)
    log(f"diagnostics stage finished in {time.perf_counter() - t0:.0f} s")
    return scales
