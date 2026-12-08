"""Length-scale upper-bound experiment, in stages.

train     verify and import the unconstrained Model B (B), fit L18 on the same 15 training days, training
          diagnostics (hyperparameters, bound, LML decomposition, effective degrees of freedom), frozen record.
evaluate  predict L18 on the 15 calibration days and the 61 test days, evaluate B and L18 on both.
report    figures and REPORT.md from the exported files.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RESULTS_ROOT
from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
from ..models.shared_kernel import GPyTorchDSSEGaussianProcess
from ..provenance import git_state, package_versions, write_json
from .artifacts import context, import_and_verify
from .config import (
    CONSTRAINED_KERNEL_SPEC,
    EXPERIMENT,
    LENGTH_SCALE_UPPER_BOUND,
    MODEL_B,
    MODEL_L,
    MODEL_LABELS,
    SEASON,
    experiment_root,
    results_directory,
)
from . import training as tr

FROZEN_RECORD = "frozen_record.json"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_train(season=SEASON, results_root=RESULTS_ROOT, log=print):
    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    for sub in ("inputs", "checkpoints", "models", "validation"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    protocol = experiment_root(Path(results_root)) / "PROTOCOL.md"
    ctx = context(log)
    prov = import_and_verify(out, ctx, log)
    write_json(out / "inputs" / "provenance.json", prov)
    write_json(out / "validation" / "artifact_checks.json", prov["checks"])
    t_verify = time.perf_counter() - t0

    model_b = PerOutputNoiseDSSEGaussianProcess.load(out / "inputs" / "voltage_gp1_15days_per_output.pth")
    shared_b = GPyTorchDSSEGaussianProcess.load(out / "inputs" / "voltage_gp1_15days_shared.pth")
    train = ctx["sets"]["training"]
    model_l, shared_l, seconds = tr.fit_constrained(train["X"], train["Y"], out / "checkpoints")
    if model_l.kernel_spec != CONSTRAINED_KERNEL_SPEC or shared_l.kernel_spec != CONSTRAINED_KERNEL_SPEC:
        raise RuntimeError("The constrained kernel specification was not used in both stages.")
    log(f"L18: {model_l.kernel_string()} (shared {seconds['shared_fit_seconds']:.0f} s, "
        f"per-output {seconds['per_output_fit_seconds']:.0f} s)")
    same = tr.identical_training_data(model_b, model_l)
    # Reloaded checkpoint must be the fitted model.
    reloaded = PerOutputNoiseDSSEGaussianProcess.load(tr.checkpoint_paths(out / "checkpoints")["per_output"])
    same["l18_checkpoint_reload_identical_theta"] = bool(np.array_equal(reloaded.model.theta(), model_l.model.theta()))
    if not same["l18_checkpoint_reload_identical_theta"]:
        raise RuntimeError("Reloaded L18 checkpoint differs from the fitted model.")

    layout = ctx["layout"]
    bus_order = [int(b) for b in layout["target_buses"]]
    measured = [int(b) for b in layout["measured_buses"]]
    summaries, tables, shared_rows, traces = [], [], [], []
    for name, model, shared in ((MODEL_B, model_b, shared_b), (MODEL_L, model_l, shared_l)):
        summary, table = tr.per_output_diagnostics(model, name, bus_order, measured)
        table["simbench_name"] = [layout["bus_names"][b] for b in bus_order]
        summaries.append(summary)
        tables.append(table)
        shared_rows.append({"model": name, **tr.shared_stage(shared)})
        trace = model.optimization_frame()
        trace.insert(0, "model", name)
        traces.append(trace)
    flat = pd.DataFrame([{k: v for k, v in s.items() if k not in ("optimizer", "warm_start", "length_scale_bounds")}
                         for s in summaries])
    flat.to_csv(out / "models" / "hyperparameters.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "models" / "per_bus_training.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("optimizer", "length_scale_bounds")} for r in shared_rows]
                 ).to_csv(out / "models" / "shared_stage.csv", index=False)
    pd.concat(traces, ignore_index=True).to_csv(out / "models" / "optimization_log.csv", index=False)
    write_json(out / "validation" / "training_checks.json", same)

    paths = tr.checkpoint_paths(out / "checkpoints")
    s_b, s_l = summaries
    frozen = {
        "experiment": EXPERIMENT, "season": season, "models": MODEL_LABELS,
        "frozen_before_evaluation": True,
        "protocol_sha256": _sha256(protocol),
        "single_change": {"length_scale_bounds": list(CONSTRAINED_KERNEL_SPEC.length_scale_bounds),
                          "kernel_spec": asdict(CONSTRAINED_KERNEL_SPEC)},
        "baseline": {"source_commit": prov["source_commit"], "checkpoints": prov["copied"],
                     "extracted_predictions": prov["extracted"]},
        "checkpoints": {part: {"file": f"checkpoints/{p.name}", "sha256": _sha256(p)} for part, p in paths.items()},
        "training_summary": {MODEL_B: s_b, MODEL_L: s_l},
        "shared_stage": {r["model"]: r for r in shared_rows},
        "length_scale_reached_upper_bound": bool(s_l["length_scale_at_upper"]),
        "upper_bound": LENGTH_SCALE_UPPER_BOUND,
        "delta_lml_l18_minus_b": s_l["log_marginal_likelihood"] - s_b["log_marginal_likelihood"],
        "training_data_identical": same,
        "matching_delta_pu": prov["matching_delta_pu"],
        "representative_days": prov["representative_days"], "representative_buses": prov["representative_buses"],
        "runtime_seconds": {"verification_and_data": t_verify, **seconds, "train_stage_total": time.perf_counter() - t0},
        "hardware_note": "4-vCPU cloud container, CPU only, float64",
        "package_versions": package_versions(), "git": git_state(),
    }
    write_json(out / FROZEN_RECORD, frozen)
    log(f"ℓ = {s_l['length_scale']:.4f} (at upper bound: {s_l['length_scale_at_upper']}), "
        f"ΔLML = {frozen['delta_lml_l18_minus_b']:.1f}; frozen record written")
    return out


def load_frozen(out, results_root=RESULTS_ROOT):
    with open(out / FROZEN_RECORD, encoding="utf-8") as file:
        frozen = json.load(file)
    if _sha256(experiment_root(Path(results_root)) / "PROTOCOL.md") != frozen["protocol_sha256"]:
        raise RuntimeError("PROTOCOL.md changed after the frozen record was written.")
    for info in frozen["checkpoints"].values():
        if _sha256(out / info["file"]) != info["sha256"]:
            raise RuntimeError(f"{info['file']} differs from the frozen record.")
    for info in frozen["baseline"]["checkpoints"].values():
        if _sha256(out / info["file"]) != info["sha256"]:
            raise RuntimeError(f"{info['file']} differs from the frozen record.")
    for info in frozen["baseline"]["extracted_predictions"].values():
        if _sha256(out / info["file"]) != info["sha256"]:
            raise RuntimeError(f"{info['file']} differs from the frozen record.")
    return frozen
