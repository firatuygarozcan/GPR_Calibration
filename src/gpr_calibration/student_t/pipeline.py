"""Stages of the post-hoc Student-t experiment: calibration (incl. artifact checks), test, presentation."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..config import RESULTS_ROOT
from ..pipeline import quiet_warnings
from ..provenance import git_state, package_versions, write_json
from . import evaluation as ev
from .artifacts import file_sha256, import_and_verify
from .config import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    COVERAGE_LEVELS,
    EXPERIMENT,
    MODEL_LABELS,
    NU_BOUNDS,
    NU_PROFILE_GRID,
    REPRESENTATIVE_BUSES,
    REPRESENTATIVE_DAYS,
    SEASON,
    experiment_root,
    results_directory,
)
from .distributions import build_models, fit_gaussian_scale, fit_student_t, nu_profile


def _load(path):
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def _standardized(arrays):
    return (arrays["y"] - arrays["mu"]) / np.sqrt(arrays["var"])


def _scores(models, arrays):
    sigma = np.sqrt(arrays["var"])
    return {name: ev.score_arrays(m, arrays["y"], arrays["mu"], sigma) for name, m in models.items()}


def _fit(z):
    c = fit_gaussian_scale(z)
    t = fit_student_t(z)
    return c, t


# ---------------------------------------------------------------------------
# Calibration stage (15 calibration days only)
# ---------------------------------------------------------------------------


def run_calibration(season=SEASON, results_root=RESULTS_ROOT, log=print):
    quiet_warnings()
    t_start = time.perf_counter()
    out = results_directory(season, results_root)
    for sub in ("metrics", "validation", "inputs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    provenance = import_and_verify(out, log)
    t_verified = time.perf_counter()

    cal = _load(out / "inputs" / "model_b_calibration.npz")
    with open(out / "inputs" / "provenance.json", encoding="utf-8") as file:
        measured = json.load(file)["measured_buses"]
    masks = ev.scope_masks(cal["bus_order"], measured)
    z = _standardized(cal)

    # Final parameters on all 15 calibration days.
    t0 = time.perf_counter()
    c, t = _fit(z)
    fit_seconds = time.perf_counter() - t0
    if not (NU_BOUNDS[0] < t["nu"] and t["success"]):
        raise RuntimeError(f"Student-t fit failed: {t}")
    profile = pd.DataFrame(nu_profile(z, NU_PROFILE_GRID))
    profile["objective_minus_optimum"] = profile["objective"] - t["objective"]
    if (profile["objective_minus_optimum"] < -1e-9).any():
        raise RuntimeError("The nu profile found a lower objective than the optimizer: optimum not global.")
    profile.to_csv(out / "metrics" / "calibration_nu_profile.csv", index=False)
    models = build_models(c, t["nu"], t["k"])
    in_sample = ev.pooled_table(cal["y"], cal["mu"], masks, _scores(models, cal))
    in_sample.insert(0, "evaluation", "calibration days, in sample (final parameters)")

    # Leave-one-day-out cross-validation within the calibration days.
    t0 = time.perf_counter()
    days = cal["day"]
    folds, parts = [], {name: [] for name in models}
    for day in np.unique(days):
        test_rows, train_rows = days == day, days != day
        c_d, t_d = _fit(z[train_rows])
        m_d = build_models(c_d, t_d["nu"], t_d["k"])
        held = {k: cal[k][test_rows] for k in ("y", "mu", "var")}
        s_d = _scores(m_d, held)
        for name in models:
            parts[name].append((test_rows, s_d[name]))
        row = {"held_out_day": int(day), "c": c_d, "nu": t_d["nu"], "k": t_d["k"],
               "t_sd_multiplier": m_d["T"].sd_factor, "t_converged": t_d["success"]}
        for name in models:
            row[f"nlpd_{name}"] = float(s_d[name]["nlpd"].mean())
            row[f"crps_e4_{name}"] = ev.E4 * float(s_d[name]["crps"].mean())
            row[f"mace_{name}"] = float(np.mean([abs(s_d[name]["inside"][lv].mean() - lv) for lv in COVERAGE_LEVELS]))
        folds.append(row)
    cv_seconds = time.perf_counter() - t0
    folds = pd.DataFrame(folds)
    folds.to_csv(out / "metrics" / "calibration_cv_folds.csv", index=False)
    cv_scores = {name: ev.stack_rows(parts[name], days) for name in models}
    cv_pooled = ev.pooled_table(cal["y"], cal["mu"], masks, cv_scores)
    cv_pooled.insert(0, "evaluation", "calibration days, leave-one-day-out (held out)")
    pd.concat([cv_pooled, in_sample]).to_csv(out / "metrics" / "calibration_pooled.csv", index=False)
    cv_summary = {
        "n_folds": int(len(folds)),
        "days_T_better_than_G_nlpd": int((folds["nlpd_T"] < folds["nlpd_G"]).sum()),
        "days_T_better_than_G_c_nlpd": int((folds["nlpd_T"] < folds["nlpd_G_c"]).sum()),
        "days_T_better_than_G_c_mace": int((folds["mace_T"] < folds["mace_G_c"]).sum()),
        "nu_range": [float(folds["nu"].min()), float(folds["nu"].max())],
        "k_range": [float(folds["k"].min()), float(folds["k"].max())],
        "c_range": [float(folds["c"].min()), float(folds["c"].max())],
    }

    protocol = experiment_root(results_root) / "PROTOCOL.md"
    frozen = {
        "experiment": EXPERIMENT,
        "season": season,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen_before_test_evaluation": True,
        "protocol_sha256": file_sha256(protocol),
        "inputs": {k: v for k, v in provenance["extracted"].items()},
        "provenance_sha256": file_sha256(out / "inputs" / "provenance.json"),
        "n_calibration_predictions": int(z.size),
        "parameters": {
            "G_c": {"c": c},
            "T": {"nu": t["nu"], "k": t["k"], "predictive_sd_multiplier": models["T"].sd_factor},
        },
        "student_t_fit": t,
        "models": {name: m.as_dict() for name, m in models.items()},
        "model_labels": MODEL_LABELS,
        "cross_validation": cv_summary,
        "runtime_seconds": {"artifact_verification": t_verified - t_start, "final_fit": fit_seconds,
                            "cross_validation_15_folds": cv_seconds},
        "git": git_state(),
        "package_versions": package_versions(),
    }
    write_json(out / "frozen_parameters.json", frozen)
    log(f"c = {c:.4f}; nu = {t['nu']:.3f}, k = {t['k']:.4f} (T SD multiplier {models['T'].sd_factor:.4f})")
    log(f"CV: T better than G on {cv_summary['days_T_better_than_G_nlpd']}/15 days, "
        f"than G_c on {cv_summary['days_T_better_than_G_c_nlpd']}/15 days (NLPD)")
    return frozen


# ---------------------------------------------------------------------------
# Test stage (61 test days)
# ---------------------------------------------------------------------------


def _load_frozen(out, results_root):
    with open(out / "frozen_parameters.json", encoding="utf-8") as file:
        frozen = json.load(file)
    if file_sha256(experiment_root(results_root) / "PROTOCOL.md") != frozen["protocol_sha256"]:
        raise RuntimeError("PROTOCOL.md changed after the parameters were frozen.")
    for name, info in frozen["inputs"].items():
        if file_sha256(out / info["file"]) != info["sha256"]:
            raise RuntimeError(f"Extracted {name} arrays changed after the parameters were frozen.")
    if file_sha256(out / "inputs" / "provenance.json") != frozen["provenance_sha256"]:
        raise RuntimeError("provenance.json changed after the parameters were frozen.")
    return frozen


def _source_consistency(table, out):
    """G must reproduce the Model B test metrics of the source experiment."""
    src = pd.read_csv(out / "inputs" / "source_pooled_metrics.csv")
    rows = []
    for scope in ("all_buses", "unmeasured", "measured"):
        b = src[(src["model"] == "B") & (src["scope"] == scope) & (src["subset"] == "all_predictions")].iloc[0]
        g = table[(table["model"] == "G") & (table["scope"] == scope)].iloc[0]
        pairs = {"rmse": (g["rmse_e4"] / ev.E4, b["rmse"]), "mae": (g["mae_e4"] / ev.E4, b["mae"]),
                 "nlpd": (g["nlpd"], b["nlpd"]), "crps": (g["crps_e4"] / ev.E4, b["crps"]),
                 **{f"coverage_{ev.level_key(lv)}": (g[f"coverage_{ev.level_key(lv)}"], b[f"coverage_{int(lv * 100)}"])
                    for lv in COVERAGE_LEVELS}}
        for metric, (here, there) in pairs.items():
            ok = math.isclose(here, there, rel_tol=1e-9, abs_tol=1e-15)
            rows.append({"scope": scope, "metric": metric, "this_experiment_G": here, "source_model_B": there,
                         "match": ok})
    frame = pd.DataFrame(rows)
    if not frame["match"].all():
        raise RuntimeError(f"G does not reproduce the source Model B metrics:\n{frame[~frame['match']]}")
    return frame


def run_test(season=SEASON, results_root=RESULTS_ROOT, log=print, presentation=True):
    quiet_warnings()
    t0 = time.perf_counter()
    out = results_directory(season, results_root)
    frozen = _load_frozen(out, results_root)
    p = frozen["parameters"]
    models = build_models(p["G_c"]["c"], p["T"]["nu"], p["T"]["k"])
    test = _load(out / "inputs" / "model_b_test.npz")
    with open(out / "inputs" / "provenance.json", encoding="utf-8") as file:
        measured = json.load(file)["measured_buses"]
    bus_order = [int(b) for b in test["bus_order"]]
    masks = ev.scope_masks(bus_order, measured)
    sigma = np.sqrt(test["var"])
    y, mu, days = test["y"], test["mu"], test["day"]

    checks = {"nu_greater_than_2": models["T"].nu > 2.0}
    scores = _scores(models, test)
    for name in models:
        sd = scores[name]["sd"]
        checks[f"{name}_sd_finite_positive"] = bool(np.isfinite(sd).all() and (sd > 0).all())
        checks[f"{name}_scores_finite"] = bool(np.isfinite(scores[name]["nlpd"]).all()
                                               and np.isfinite(scores[name]["crps"]).all())
    if not all(checks.values()):
        raise RuntimeError(f"Test checks failed: {checks}")

    met = out / "metrics"
    pooled = ev.pooled_table(y, mu, masks, scores)
    checks["means_rmse_mae_identical"] = ev.identical_accuracy(pooled)
    pooled.to_csv(met / "test_pooled.csv", index=False)
    consistency = _source_consistency(pooled, out)
    consistency.to_csv(out / "validation" / "source_model_b_consistency.csv", index=False)
    checks["G_reproduces_source_model_B_metrics"] = bool(consistency["match"].all())

    t_boot = time.perf_counter()
    boot = ev.bootstrap_differences(scores, days, masks)
    boot_seconds = time.perf_counter() - t_boot
    boot.to_csv(met / "test_bootstrap_differences.csv", index=False)

    bus = ev.bus_table(y, mu, bus_order, measured, scores)
    bus.to_csv(met / "test_bus.csv", index=False)
    unmeasured_buses = [b for b in bus_order if b not in set(measured)]
    measured_buses = [b for b in bus_order if b in set(measured)]
    ev.wins(bus, "bus", {"all": None, "unmeasured": unmeasured_buses, "measured": measured_buses}).to_csv(
        met / "test_bus_wins.csv", index=False)
    daily = ev.daily_table(y, mu, days, scores)
    daily.to_csv(met / "test_daily.csv", index=False)
    ev.wins(daily, "day_of_year").to_csv(met / "test_daily_wins.csv", index=False)

    z = (y - mu) / sigma
    ev.tail_table(models, z, masks).to_csv(met / "test_tail_exceedance.csv", index=False)
    ev.moments_table(z, masks).to_csv(met / "test_standardized_residual_moments.csv", index=False)
    ev.pit_table(models, y, mu, sigma, masks).to_csv(met / "test_pit.csv", index=False)
    ev.reliability_table(models, y, mu, sigma, masks).to_csv(met / "test_reliability.csv", index=False)
    ranking = ev.ranking_check(models, y, mu, sigma)
    write_json(met / "test_ranking_check.json", ranking)

    runtime = {"test_evaluation_seconds_total": time.perf_counter() - t0, "bootstrap_seconds": boot_seconds,
               "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
               **{f"calibration_{k}": v for k, v in frozen["runtime_seconds"].items()},
               "hardware_note": "4-vCPU cloud container, CPU only, float64"}
    write_json(met / "runtime.json", runtime)
    write_json(out / "validation" / "test_checks.json", checks)
    write_json(out / "manifest.json", {
        "experiment": EXPERIMENT, "season": season, "models": MODEL_LABELS,
        "parameters": frozen["parameters"], "frozen_parameters_sha256": file_sha256(out / "frozen_parameters.json"),
        "representative_days": REPRESENTATIVE_DAYS, "representative_buses": REPRESENTATIVE_BUSES,
        "test_evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": git_state(),
    })
    log(f"test stage done in {runtime['test_evaluation_seconds_total']:.1f} s")
    if presentation:
        rebuild_presentation(season, results_root)
    return pooled


def rebuild_presentation(season=SEASON, results_root=RESULTS_ROOT):
    from .figures import make_figures
    from .report import write_report

    out = results_directory(season, results_root)
    make_figures(out)
    path = write_report(out)
    with open(out / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    manifest["files"] = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                               if p.is_file() and p.name != "manifest.json")
    write_json(out / "manifest.json", manifest)
    return path
