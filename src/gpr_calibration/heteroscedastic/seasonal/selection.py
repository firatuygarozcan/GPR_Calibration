"""Corrected variance-model selection (protocol v2) on the five variance-model days.

Stage A (level). Constant models over ``INTERCEPT_PENALTY_PATH`` (0 = direct
re-estimation, inf = anchored to the GP's w0_i); lam_int* = the CV minimum.

Stage B (input dependence). For every feature set (all 63 subsets of the six
candidates) and intercept treatment (direct, Stage-A optimum, anchored):

* shared:      lam_shared over the full slope path, CV minimum;
* partial:     lam_shared fixed at the shared optimum, lam_dev over the path, CV minimum;
* independent: lam_dev over the path, CV minimum.

Each (feature set, structure, treatment) at its CV-optimal penalty is a model
class. B = the simplest class within one SE (paired day-wise differences) of
the best class; simplicity: structure, number of features, anchoring, score.
D1 = the best class. C = the direct constant refit (lam_int = 0).

All scores are leave-one-variance-model-day-out; feature standardization and
clipping ranges are fitted inside each fold (``variance_model.cross_validate``).
Nothing in this module loads data: it receives development arrays only.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import variance_model as vm
from . import protocol

_WORK = {}


def _init_worker(e, v_lat, w0, features, days):
    _WORK.update(e=e, v_lat=v_lat, w0=w0, features=features, days=days)


def _cv(spec, Z):
    per_day = vm.cross_validate(spec, _WORK["e"], _WORK["v_lat"], _WORK["w0"], Z, _WORK["days"])
    return per_day


def _row(spec, per_day, treatment, path_role):
    return {
        **spec.as_dict(),
        "treatment": treatment,
        "path_role": path_role,
        "cv_nlpd": float(per_day["nlpd"].mean()),
        "cv_crps": float(per_day["crps"].mean()),
        "cv_z_rms": float(per_day["z_rms"].mean()),
        "all_folds_converged": bool(per_day["converged"].all()),
        "max_intercepts_at_bound": int(per_day["intercepts_at_bound"].max()),
        "max_clipped_fraction": float(per_day["max_clipped_fraction"].max()),
        "per_day_nlpd": per_day.set_index("held_out_day")["nlpd"].to_dict(),
        "per_day_crps": per_day.set_index("held_out_day")["crps"].to_dict(),
    }


def _feature_set_task(args):
    """All three structures of one feature set and intercept treatment (penalty paths + CV optima)."""
    features, lam_int, treatment = args
    Z = vm.feature_tensor(features, _WORK["features"], _WORK["v_lat"])
    rows = []
    path = protocol.SLOPE_PENALTY_PATH
    shared = []
    for lam in path:
        spec = vm.VarianceSpec(tuple(features), "shared", lam_int, lam_shared=lam,
                               clip=protocol.CLIP_FEATURES_TO_DEVELOPMENT_RANGE)
        shared.append(_row(spec, _cv(spec, Z), treatment, "shared_path"))
    rows += shared
    lam_shared_opt = shared[int(np.argmin([r["cv_nlpd"] for r in shared]))]["lam_shared"]
    for lam in path:
        spec = vm.VarianceSpec(tuple(features), "partial", lam_int, lam_shared=lam_shared_opt, lam_dev=lam,
                               clip=protocol.CLIP_FEATURES_TO_DEVELOPMENT_RANGE)
        rows.append(_row(spec, _cv(spec, Z), treatment, "partial_path"))
    for lam in path:
        spec = vm.VarianceSpec(tuple(features), "independent", lam_int, lam_dev=lam,
                               clip=protocol.CLIP_FEATURES_TO_DEVELOPMENT_RANGE)
        rows.append(_row(spec, _cv(spec, Z), treatment, "independent_path"))
    return rows


def _paired(per_day_a, per_day_b):
    days = sorted(per_day_a)
    d = np.array([per_day_a[k] - per_day_b[k] for k in days])
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    return float(d.mean()), se, int((d < 0).sum())


def stage_a(e, v_lat, w0, days):
    _init_worker(e, v_lat, w0, None, days)
    rows = []
    for lam in protocol.INTERCEPT_PENALTY_PATH:
        spec = vm.VarianceSpec((), "constant", lam)
        rows.append(_row(spec, _cv(spec, np.zeros(e.shape + (0,))), "stage_a", "intercept_path"))
    table = pd.DataFrame(rows)
    best = int(table["cv_nlpd"].idxmin())
    lam_star = float(table.loc[best, "lam_int"])
    table["selected"] = table.index == best
    return table, lam_star


def _treatments(lam_star):
    out = [("anchored", math.inf), ("direct", 0.0)]
    if not (lam_star == 0.0 or math.isinf(lam_star)):
        out.insert(1, ("stage_a", lam_star))
    return out


def stage_b(e, v_lat, w0, features, days, lam_star, workers=4):
    tasks = [(fs, lam, name) for name, lam in _treatments(lam_star) for fs in protocol.FEATURE_SETS]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(e, v_lat, w0, features, days)) as pool:
        rows = [r for chunk in pool.map(_feature_set_task, tasks, chunksize=2) for r in chunk]
    paths_table = pd.DataFrame(rows)
    paths_table["features"] = paths_table["features"].map(tuple)
    # one class per (features, structure, treatment): its CV-optimal penalty
    paths_table["is_class_optimum"] = False
    keys = ["features", "structure", "treatment"]
    optimum_index = paths_table.groupby(keys)["cv_nlpd"].idxmin()
    paths_table.loc[optimum_index.to_numpy(), "is_class_optimum"] = True
    classes = paths_table[paths_table["is_class_optimum"]].copy().reset_index(drop=True)
    slope_lam = np.where(classes["structure"] == "shared", classes["lam_shared"], classes["lam_dev"])
    classes["penalty_at_path_boundary"] = np.isin(slope_lam, [protocol.SLOPE_PENALTY_PATH[0],
                                                               protocol.SLOPE_PENALTY_PATH[-1]])
    best_i = int(classes["cv_nlpd"].idxmin())
    best = classes.loc[best_i]
    diffs = [_paired(r["per_day_nlpd"], best["per_day_nlpd"]) for _, r in classes.iterrows()]
    classes["diff_to_best"] = [d[0] for d in diffs]
    classes["diff_to_best_se"] = [d[1] for d in diffs]
    classes["within_one_se"] = classes["diff_to_best"] <= protocol.ONE_SE_MULTIPLIER * classes["diff_to_best_se"]
    classes.loc[best_i, "within_one_se"] = True
    classes["structure_rank"] = classes["structure"].map(protocol.STRUCTURE_RANK)
    classes["n_features"] = classes["features"].map(len)
    classes["anchoring_rank"] = classes["treatment"].map(protocol.ANCHORING_RANK)
    ordered = classes[classes["within_one_se"]].sort_values(
        ["structure_rank", "n_features", "anchoring_rank", "cv_nlpd", "label"])
    selected_i = int(ordered.index[0])
    classes["selected_B"] = classes.index == selected_i
    classes["cv_best_D1"] = classes.index == best_i
    return paths_table, classes, selected_i, best_i


def spec_from_row(row):
    return vm.VarianceSpec(tuple(row["features"]), row["structure"], float(row["lam_int"]),
                           float(row["lam_shared"]), float(row["lam_dev"]), bool(row["clip"]))


def run(e, v_lat, w0, features, days, workers=4, log=print):
    a_table, lam_star = stage_a(e, v_lat, w0, days)
    log(f"  stage A: lam_int* = {lam_star:g}")
    paths_table, classes, sel_i, best_i = stage_b(e, v_lat, w0, features, days, lam_star, workers)
    B = classes.loc[sel_i]
    D1 = classes.loc[best_i]
    log(f"  stage B: {len(paths_table)} penalty-path fits, {len(classes)} classes, "
        f"{int(classes['within_one_se'].sum())} within one SE; B = {B['label']}; D1 = {D1['label']}")
    # matched constant for the verdict: same intercept treatment as B
    matched = a_table[a_table["lam_int"] == B["lam_int"]]
    if matched.empty:
        raise RuntimeError("Matched constant model missing from Stage A.")
    m = matched.iloc[0]
    diff, se, better = _paired(B["per_day_nlpd"], m["per_day_nlpd"])
    diff_c, se_c, better_c = _paired(B["per_day_crps"], m["per_day_crps"])
    verdict = {
        "matched_constant_label": m["label"],
        "cv_nlpd_diff_B_minus_matched_constant": diff, "se": se, "days_B_better": better,
        "cv_crps_diff_B_minus_matched_constant": diff_c, "crps_se": se_c, "crps_days_B_better": better_c,
        "heteroscedasticity_supported": bool(diff < -protocol.VERDICT_SE * se),
        "rule": f"supported if mean paired LODO NLPD difference < -{protocol.VERDICT_SE:g} SE",
    }
    C = vm.VarianceSpec((), "constant", 0.0)
    summary = {
        "stage_a_lam_int_star": "inf" if math.isinf(lam_star) else lam_star,
        "n_penalty_path_fits": int(len(paths_table)),
        "n_classes": int(len(classes)),
        "n_within_one_se": int(classes["within_one_se"].sum()),
        "B_label": B["label"], "D1_label": D1["label"], "C_label": C.label(),
        "B_cv_nlpd": float(B["cv_nlpd"]), "D1_cv_nlpd": float(D1["cv_nlpd"]),
        "B_penalty_at_path_boundary": bool(B["penalty_at_path_boundary"]),
        "verdict": verdict,
    }
    return {"stage_a": a_table, "paths": paths_table, "classes": classes, "B": spec_from_row(B),
            "D1": spec_from_row(D1), "C": C, "summary": summary}
