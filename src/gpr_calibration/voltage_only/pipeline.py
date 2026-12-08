"""Voltage-only normalization ablation, in stages.

diagnostics  training-only preprocessing diagnostics (before the protocol and before any fit).
train        verify and import Model A, fit B-E on the same 15 training days, training diagnostics, validation
             checks (literal p.u. equivalence, jitter, optimizer start, bounds, reload), frozen record.
evaluate     predict B-E on the 15 calibration days and the 61 test days, evaluate A-E on both.
report       figures and REPORT.md from the exported files.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..config import RESULTS_ROOT
from .artifacts import context
from .config import EXPERIMENT, SEASON, results_directory


def run_diagnostics(season=SEASON, results_root=RESULTS_ROOT, log=print):
    from . import diagnostics

    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(log)
    scales = diagnostics.run(ctx, out, log)
    log(f"diagnostics stage finished in {time.perf_counter() - t0:.0f} s")
    return scales


# ---------------------------------------------------------------------------
# Training stage
# ---------------------------------------------------------------------------

FROZEN_RECORD = "frozen_record.json"


def _sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flat(rows):
    return pd.DataFrame([{k: v for k, v in r.items() if k not in ("optimizer", "warm_start")} for r in rows])


def run_train(season=SEASON, results_root=RESULTS_ROOT, log=print):
    from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
    from ..models.shared_kernel import GPyTorchDSSEGaussianProcess
    from ..provenance import git_state, package_versions, write_json
    from . import training as tr
    from .artifacts import import_and_verify
    from .config import (CONFIGURATIONS, JITTER_FACTORS, KERNEL_SPEC, MODEL_A, MODEL_LABELS, RESTART_LENGTH_SCALES,
                         STANDARDIZE, TRAINED_MODELS, experiment_root)

    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    for sub in ("inputs", "checkpoints", "models", "validation"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    protocol = experiment_root(Path(results_root)) / "PROTOCOL.md"
    with open(out / "preprocessing" / "scales.json", encoding="utf-8") as file:
        scales = json.load(file)
    ctx = context(log)
    prov = import_and_verify(out, ctx, log)
    write_json(out / "inputs" / "provenance.json", prov)
    write_json(out / "validation" / "artifact_checks.json", prov["checks"])
    t_verify = time.perf_counter() - t0

    layout = ctx["layout"]
    bus_order = [int(b) for b in layout["target_buses"]]
    measured = [int(b) for b in layout["measured_buses"]]
    train = ctx["sets"]["training"]
    Xv, Y = train["X_v"], train["Y"]
    if list(Xv.columns) != scales["voltage_input_columns"] or len(Xv) != scales["n_training_rows"]:
        raise RuntimeError("Training |V| inputs differ from the diagnostics stage.")

    model_a = PerOutputNoiseDSSEGaussianProcess.load(out / "inputs" / "voltage_gp1_15days_per_output.pth")
    shared_a = GPyTorchDSSEGaussianProcess.load(out / "inputs" / "voltage_gp1_15days_shared.pth")
    summaries, tables, shared_rows, traces = [], [], [], []
    s, t = tr.per_output_diagnostics(model_a, MODEL_A, bus_order, measured, STANDARDIZE)
    summaries.append(s)
    tables.append(t)
    shared_rows.append({"model": MODEL_A, **tr.shared_stage(shared_a)})
    trace = model_a.optimization_frame()
    trace.insert(0, "model", MODEL_A)
    traces.append(trace)

    checks, seconds, restarts, jitter, checkpoints = {}, {}, [], [], {}
    for name in TRAINED_MODELS:
        model, shared, sec = tr.fit_model(name, Xv, Y, out / "checkpoints")
        seconds[name] = sec
        log(f"{name}: {model.kernel_string()} (shared {sec['shared_fit_seconds']:.0f} s, "
            f"per-output {sec['per_output_fit_seconds']:.0f} s)")
        paths = tr.checkpoint_paths(out / "checkpoints", name)
        checkpoints[name] = {part: {"file": f"checkpoints/{p.name}", "sha256": _sha256(p)} for part, p in paths.items()}
        c = {"scaling": tr.scaling_checks(model, shared, Xv, Y, name, scales),
             "literal_pu_equivalence": tr.literal_pu_check(model, Xv, Y, name),
             "checkpoint_reload": tr.reload_check(model, paths["per_output"], Xv)}
        rows = tr.jitter_check(model, Xv, JITTER_FACTORS)
        for r in rows:
            r["model"] = name
        jitter.extend(rows)
        c["jitter_negligible"] = all(r["negligible"] for r in rows)
        checks[name] = c
        s, t = tr.per_output_diagnostics(model, name, bus_order, measured, CONFIGURATIONS[name]["input_scaling"])
        summaries.append(s)
        tables.append(t)
        shared_rows.append({"model": name, **tr.shared_stage(shared)})
        trace = model.optimization_frame()
        trace.insert(0, "model", name)
        traces.append(trace)
        log(f"  checks passed; literal p.u. LML rel. diff {c['literal_pu_equivalence']['lml_rel_diff']:.1e}; "
            f"jitter negligible: {c['jitter_negligible']}")
    for name in TRAINED_MODELS:
        restarts.extend(tr.restart_check(name, Xv, Y, _load_trained(out, name), RESTART_LENGTH_SCALES))
        log(f"{name}: restarts ΔLML {[round(r['delta_lml_internal'], 4) for r in restarts if r['model'] == name]}")

    for r in shared_rows:
        r.pop("optimizer", None)
    summary_frame = _flat(summaries)
    summary_frame.to_csv(out / "models" / "hyperparameters.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "models" / "per_bus_training.csv", index=False)
    pd.DataFrame(shared_rows).to_csv(out / "models" / "shared_stage.csv", index=False)
    pd.concat(traces, ignore_index=True).to_csv(out / "models" / "optimization_log.csv", index=False)
    pd.DataFrame(restarts).to_csv(out / "validation" / "restart_check.csv", index=False)
    pd.DataFrame(jitter).to_csv(out / "validation" / "jitter_check.csv", index=False)
    write_json(out / "validation" / "training_checks.json", checks)

    frozen = {
        "experiment": EXPERIMENT, "season": season, "models": MODEL_LABELS, "configurations": CONFIGURATIONS,
        "frozen_before_evaluation": True, "protocol_sha256": _sha256(protocol),
        "kernel_spec_internal": asdict(KERNEL_SPEC), "scales": {k: scales[k] for k in ("S_x_pu", "S_y_pu")},
        "voltage_input_columns": scales["voltage_input_columns"],
        "model_a": {"source_commit": prov["source_commit"], "checkpoints": prov["copied"],
                    "extracted_predictions": prov["extracted"]},
        "checkpoints": checkpoints,
        "training_summary": {s["model"]: {k: v for k, v in s.items()} for s in summaries},
        "shared_stage": {r["model"]: r for r in shared_rows},
        "checks": checks,
        "restart_flags": {r["model"] + f"_start_{r['start_length_scale_internal']:g}": r["flag_local_optimum"]
                          for r in restarts},
        "matching_delta_pu": prov["matching_delta_pu"],
        "representative_days": prov["representative_days"],
        "representative_calibration_days": prov["representative_calibration_days"],
        "representative_buses": prov["representative_buses"],
        "runtime_seconds": {"verification_and_data": t_verify, "fits": seconds,
                            "train_stage_total": time.perf_counter() - t0},
        "hardware_note": "4-vCPU cloud container, CPU only, float64",
        "package_versions": package_versions(), "git": git_state(),
    }
    write_json(out / FROZEN_RECORD, frozen)
    log(f"train stage finished in {time.perf_counter() - t0:.0f} s; frozen record written")
    return out


def _load_trained(out, name):
    from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
    from . import training as tr

    return PerOutputNoiseDSSEGaussianProcess.load(tr.checkpoint_paths(out / "checkpoints", name)["per_output"])


def load_frozen(out, results_root=RESULTS_ROOT):
    from .config import experiment_root

    with open(out / FROZEN_RECORD, encoding="utf-8") as file:
        frozen = json.load(file)
    if _sha256(experiment_root(Path(results_root)) / "PROTOCOL.md") != frozen["protocol_sha256"]:
        raise RuntimeError("PROTOCOL.md changed after the frozen record was written.")
    files = [info for parts in frozen["checkpoints"].values() for info in parts.values()]
    files += list(frozen["model_a"]["checkpoints"].values()) + list(frozen["model_a"]["extracted_predictions"].values())
    for info in files:
        if _sha256(out / info["file"]) != info["sha256"]:
            raise RuntimeError(f"{info['file']} differs from the frozen record.")
    return frozen


# ---------------------------------------------------------------------------
# Evaluation stage
# ---------------------------------------------------------------------------


def _load_arrays(path):
    import numpy as np

    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def novelty_table(models, inputs, sigma, day_set):
    """Nearest-neighbour distance of every evaluated input row to the training rows (model's internal input space),
    relative to the learned length scale, and its rank correlation with sigma over time (bus median)."""
    import numpy as np
    from scipy.spatial.distance import cdist

    from .evaluation import spearman_by_bus

    rows = []
    for name, model in models.items():
        u = model.transform_inputs(inputs[name])
        nn = cdist(u, model.model.train_x.numpy()).min(axis=1)
        ell = float(model.model.hyperparameters()["length_scale"])
        rho = spearman_by_bus(sigma[name], np.repeat(nn[:, None], sigma[name].shape[1], axis=1))
        q = np.quantile(nn / ell, [0.05, 0.5, 0.95])
        rows.append({"day_set": day_set, "model": name, "length_scale_internal": ell,
                     "nn_distance_median": float(np.median(nn)), "nn_over_length_scale_p05": float(q[0]),
                     "nn_over_length_scale_median": float(q[1]), "nn_over_length_scale_p95": float(q[2]),
                     "rbf_correlation_at_median_nn": float(np.exp(-0.5 * q[1] ** 2)),
                     "bus_median_spearman_sigma_vs_nn_distance": float(np.median(rho)),
                     "bus_min_spearman_sigma_vs_nn_distance": float(np.min(rho)),
                     "bus_max_spearman_sigma_vs_nn_distance": float(np.max(rho))})
    return pd.DataFrame(rows)


def run_evaluate(season=SEASON, results_root=RESULTS_ROOT, log=print, presentation=True):
    import numpy as np

    from ..models.per_output_noise import PerOutputNoiseDSSEGaussianProcess
    from ..provenance import write_json
    from ..two_stage import models as md
    from . import training as tr
    from .artifacts import representative_days
    from .config import MODEL_A, MODELS, REPRESENTATIVE_CALIBRATION_RANK, TRAINED_MODELS
    from .evaluation import evaluate_day_set

    t0 = time.perf_counter()
    out = results_directory(season, Path(results_root))
    frozen = load_frozen(out, results_root)
    for sub in ("predictions", "metrics", "validation"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ctx = context(log)
    layout = ctx["layout"]
    bus_order = [int(b) for b in layout["target_buses"]]
    if ctx["voltage_columns"] != frozen["voltage_input_columns"]:
        raise RuntimeError("|V| input columns differ from the frozen record.")
    models = {MODEL_A: PerOutputNoiseDSSEGaussianProcess.load(out / frozen["model_a"]["checkpoints"]["per_output"]["file"])}
    for name in TRAINED_MODELS:
        models[name] = PerOutputNoiseDSSEGaussianProcess.load(
            out / frozen["checkpoints"][name]["per_output"]["file"])
    w = {name: np.asarray(m.noise_levels(), float) * np.asarray(m.y_train_std_, float) ** 2 for name, m in models.items()}
    delta = np.asarray(frozen["matching_delta_pu"], float)
    rep, _ = representative_days(ctx["sets"]["test"])
    rep_cal, _ = representative_days(ctx["sets"]["calibration"], REPRESENTATIVE_CALIBRATION_RANK)
    if rep != frozen["representative_days"] or rep_cal != frozen["representative_calibration_days"]:
        raise RuntimeError("Representative days differ from the frozen record.")

    checks, timing, novelty = {"stage": "evaluate"}, {}, []
    for day_set in ("calibration", "test"):
        data = ctx["sets"][day_set]
        a = _load_arrays(out / frozen["model_a"]["extracted_predictions"][day_set]["file"])
        y = data["Y"].to_numpy(float)
        if not (np.array_equal(y, a["y"]) and a["bus_order"].tolist() == bus_order
                and np.array_equal(data["meta"]["day"].to_numpy(int), a["day"])
                and np.array_equal(data["meta"]["simbench_step"].to_numpy(int), a["step"])):
            raise RuntimeError(f"{day_set}: rebuilt targets, bus order or rows differ from A's arrays.")
        preds = {MODEL_A: (a["mu"], np.sqrt(a["var"]))}
        parts = {MODEL_A: (a["var_latent"], w[MODEL_A])}
        checks[f"{day_set}_A_latent_plus_noise_equals_variance_max_rel"] = float(
            np.max(np.abs(a["var_latent"] + w[MODEL_A][None, :] - a["var"]) / a["var"]))
        for name in TRAINED_MODELS:
            start = time.perf_counter()
            mom = md.predict_moments(models[name], data["X_v"], data["meta"])
            timing[f"{name}_prediction_{day_set}_seconds"] = time.perf_counter() - start
            checks[f"{day_set}_{name}_moment_conversion"] = md.check_predict_consistency(
                models[name], data["X_v"], data["meta"], mom)
            rel = float(np.max(np.abs(mom["v_lat"] + w[name][None, :] - mom["v_pred"]) / mom["v_pred"]))
            checks[f"{day_set}_{name}_latent_plus_noise_equals_variance_max_rel"] = rel
            ok = bool(np.isfinite(mom["mean"]).all() and np.isfinite(mom["v_pred"]).all() and (mom["v_pred"] > 0).all()
                      and rel <= 1e-9)
            checks[f"{day_set}_{name}_finite_positive"] = ok
            if not ok:
                raise RuntimeError(f"{day_set}: invalid predictions of {name}.")
            np.savez_compressed(out / "predictions" / f"model_{name.lower()}_{day_set}.npz", y=y, mu=mom["mean"],
                                var=mom["v_pred"], var_latent=mom["v_lat"], noise_variance=w[name], day=a["day"],
                                step=a["step"], bus_order=np.asarray(bus_order))
            preds[name] = (mom["mean"], np.sqrt(mom["v_pred"]))
            parts[name] = (mom["v_lat"], w[name])
        preds = {m: preds[m] for m in MODELS}
        parts = {m: parts[m] for m in MODELS}
        inputs = {m: (data["X"] if m == MODEL_A else data["X_v"]) for m in MODELS}
        novelty.append(novelty_table(models, inputs, {m: preds[m][1] for m in MODELS}, day_set))
        log(f"[{day_set}] {len(np.unique(a['day']))} days, {y.shape[0]} time steps")
        start = time.perf_counter()
        evaluate_day_set(preds, parts, y, a["day"], layout, delta, out / "metrics" / f"{day_set}_days", log)
        timing[f"evaluation_{day_set}_seconds"] = time.perf_counter() - start
    pd.concat(novelty, ignore_index=True).to_csv(out / "metrics" / "input_novelty.csv", index=False)
    write_json(out / "validation" / "evaluation_checks.json", checks)
    write_json(out / "metrics" / "runtime.json", {"train": frozen["runtime_seconds"], "evaluate": timing,
                                                  "evaluate_stage_total": time.perf_counter() - t0,
                                                  "hardware_note": frozen["hardware_note"]})
    write_manifest(out, frozen)
    if presentation:
        rebuild_presentation(season, results_root)
    log(f"evaluation stage finished in {time.perf_counter() - t0:.0f} s")
    return out


def write_manifest(out, frozen):
    from ..provenance import git_state, package_versions, write_json
    from .config import MODEL_LABELS

    manifest = {
        "experiment": EXPERIMENT, "season": frozen["season"], "models": MODEL_LABELS,
        "frozen_record_sha256": _sha256(out / FROZEN_RECORD),
        "length_scale_internal": {m: s["length_scale"] for m, s in frozen["training_summary"].items()},
        "representative_days": frozen["representative_days"],
        "representative_calibration_days": frozen["representative_calibration_days"],
        "representative_buses": frozen["representative_buses"],
        "git": git_state(), "package_versions": package_versions(),
        "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                        if p.is_file() and p.name != "manifest.json"),
    }
    write_json(out / "manifest.json", manifest)


def rebuild_presentation(season=SEASON, results_root=RESULTS_ROOT):
    from .figures import make_figures
    from .report import write_report

    out = results_directory(season, Path(results_root))
    frozen = load_frozen(out, results_root)
    make_figures(out)
    path = write_report(out)
    write_manifest(out, frozen)
    return path


LOCAL_RESTART_FACTORS = (0.25, 0.5, 2.0, 4.0)


def run_local_restarts(season=SEASON, results_root=RESULTS_ROOT, log=print):
    """Supplementary validation (deviation 1): per-output-stage restarts around the fitted optimum of B-E."""
    from ..provenance import write_json
    from . import training as tr
    from .config import TRAINED_MODELS

    out = results_directory(season, Path(results_root))
    load_frozen(out, results_root)
    ctx = context(log)
    train = ctx["sets"]["training"]
    rows = []
    for name in TRAINED_MODELS:
        rows.extend(tr.local_restart_check(name, train["X_v"], train["Y"], _load_trained(out, name),
                                           LOCAL_RESTART_FACTORS))
        log(f"{name}: ΔLML {[round(r['delta_lml_internal'], 4) for r in rows if r['model'] == name]}")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "validation" / "local_restart_check.csv", index=False)
    write_json(out / "validation" / "local_restart_note.json", {
        "status": "supplementary validation, not pre-specified (deviation 1 of REPORT.md)",
        "reason": "the pre-specified shared-stage restarts (start l = 0.1 and 10) stalled in a region where the RBF "
                  "correlations between training rows vanish and dLML/dlog l = 0, so they could not test for "
                  "alternative optima",
        "decided": "after the training stage, before any prediction of B-E on calibration or test days",
        "factors": list(LOCAL_RESTART_FACTORS), "all_returned_to_optimum": bool(frame["returned_to_optimum"].all()),
        "any_flagged_local_optimum": bool(frame["flag_local_optimum"].any())})
    return frame
