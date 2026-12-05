"""Pre-declared model-selection protocol on the five variance-model days only.

All scores are leave-one-day-out (LODO) cross-validated: each of the five
held-out days is predicted by a variance model fitted on the other four, with
feature standardization and clipping ranges fitted inside the fold. The unit
of resampling is the day (15-min residuals are strongly autocorrelated within
a day and across buses). The test days are not touched.

Stage A - residual-variance level (constant models only).
    ``lam_int`` in ``LAM_INT_GRID`` (0 = direct re-estimation of w_i, inf = the
    GP's own w0_i). Choose the *largest* ``lam_int`` whose mean CV NLPD is within
    one standard error (paired day-wise differences) of the best (one-SE rule
    towards the GP's training estimate, i.e. towards fewer data-driven degrees
    of freedom).

Stage B - input dependence. Every feature set x pooling structure x slope
    penalty, for three intercept treatments: direct (0), the Stage-A choice and
    fixed level (inf). The best non-constant spec by mean CV NLPD is found;
    then the simplest spec within one SE of it is selected (simplicity order:
    structure shared < partial < independent, fewer features, stronger slope
    penalty, stronger anchoring).

Control C - the constant model with the same intercept treatment as the
    selected B (so B - C isolates the input dependence). C_direct (lam_int = 0)
    is reported as a second constant control.

Verdict - heteroscedasticity is called *supported by the variance-model
    data* only if B beats C in LODO CV by more than one SE of the paired
    day-wise NLPD differences. The selected B is evaluated on the test days
    either way (the experiment's purpose), with the verdict reported.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import variance_model as vm

LAM_INT_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, math.inf)
FEATURE_SETS = (
    ("p_sum",), ("q_sum",), ("v_mean",), ("v_spread",), ("p_min",),
    ("p_sum", "q_sum"), ("p_sum", "v_mean", "v_spread"), ("p_sum", "q_sum", "v_mean", "v_spread", "p_min"),
    ("log_v_lat",), ("p_sum", "log_v_lat"),
)
SHARED_LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
PARTIAL_LAMS = ((1e-3,), (1e-3, 1e-2, 1e-1))  # (lam_shared grid, lam_dev grid)
INDEPENDENT_LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
SELECTION_SCORE = "nlpd"


def _lam_key(lam):
    return math.inf if math.isinf(lam) else float(lam)


def _evaluate(specs, e, v_lat, w0, operating, days):
    rows, per_day = [], {}
    reference = vm.original_rows(e, v_lat, w0, days)
    for spec in specs:
        Z = vm.feature_tensor(spec.features, operating, v_lat)
        frame = vm.cross_validate(spec, e, v_lat, w0, Z, days)
        per_day[spec.label()] = frame
        rank, k, stiffness = spec.complexity()
        rows.append({**spec.as_dict(), "complexity_rank": rank, "n_features": k, "stiffness": stiffness,
                     "anchoring": -1.0 if spec.lam_int == 0 else (1e9 if math.isinf(spec.lam_int) else math.log10(spec.lam_int)),
                     **vm.summarize_cv(frame, reference),
                     "all_folds_converged": bool(frame["converged"].all()),
                     "max_intercepts_at_bound": int(frame["intercepts_at_bound"].max()),
                     "max_clipped_fraction": float(frame["max_clipped_fraction"].max()) if "max_clipped_fraction" in frame else 0.0})
    return pd.DataFrame(rows), per_day, reference


def _within_one_se(per_day, best_label, score=SELECTION_SCORE):
    best = per_day[best_label].set_index("held_out_day")[score]
    out = {}
    for label, frame in per_day.items():
        diff = frame.set_index("held_out_day")[score] - best
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        out[label] = {"diff_to_best": float(diff.mean()), "se": se, "within": float(diff.mean()) <= se}
    return out


def stage_a(e, v_lat, w0, operating, days):
    specs = vm.spec_grid_constant(LAM_INT_GRID)
    table, per_day, reference = _evaluate(specs, e, v_lat, w0, operating, days)
    best = table.loc[table[f"cv_{SELECTION_SCORE}"].idxmin(), "label"]
    within = _within_one_se(per_day, best)
    table["diff_to_best"] = table["label"].map(lambda l: within[l]["diff_to_best"])
    table["diff_to_best_se"] = table["label"].map(lambda l: within[l]["se"])
    table["within_one_se"] = table["label"].map(lambda l: within[l]["within"])
    chosen = table[table["within_one_se"]].sort_values("anchoring", ascending=False).iloc[0]
    return table, per_day, reference, {"best_label": best, "selected_label": chosen["label"],
                                       "selected_lam_int": float(chosen["lam_int"])}


def stage_b(e, v_lat, w0, operating, days, lam_int_selected):
    treatments = sorted({0.0, _lam_key(lam_int_selected), math.inf}, key=lambda x: (math.isinf(x), x))
    specs = []
    for lam in treatments:
        specs += vm.spec_grid_features(FEATURE_SETS, lam, SHARED_LAMS, PARTIAL_LAMS, INDEPENDENT_LAMS)
    table, per_day, reference = _evaluate(specs, e, v_lat, w0, operating, days)
    best = table.loc[table[f"cv_{SELECTION_SCORE}"].idxmin(), "label"]
    within = _within_one_se(per_day, best)
    table["diff_to_best"] = table["label"].map(lambda l: within[l]["diff_to_best"])
    table["diff_to_best_se"] = table["label"].map(lambda l: within[l]["se"])
    table["within_one_se"] = table["label"].map(lambda l: within[l]["within"])
    candidates = table[table["within_one_se"]].sort_values(
        ["complexity_rank", "n_features", "stiffness", "anchoring", f"cv_{SELECTION_SCORE}"],
        ascending=[True, True, True, False, True])
    return table, per_day, reference, {"best_label": best, "selected_label": candidates.iloc[0]["label"],
                                       "n_specs": int(len(table)), "n_within_one_se": int(len(candidates)),
                                       "intercept_treatments": [("inf" if math.isinf(x) else x) for x in treatments]}


def spec_from_row(row):
    return vm.VarianceSpec(tuple(row["features"]), row["structure"], float(row["lam_int"]),
                           float(row["lam_shared"]), float(row["lam_dev"]), bool(row["clip"]))


def paired(per_day_a, per_day_b, score):
    merged = per_day_a.merge(per_day_b, on="held_out_day", suffixes=("_a", "_b"))
    diff = merged[f"{score}_a"] - merged[f"{score}_b"]
    return {"mean_diff": float(diff.mean()), "se": float(diff.std(ddof=1) / math.sqrt(len(diff))),
            "days_a_better": int((diff < 0).sum()), "n_days": int(len(diff)),
            "per_day": {int(d): float(x) for d, x in zip(merged["held_out_day"], diff)}}


def run_protocol(e, v_lat, w0, operating, days, log=print):
    a_table, a_per_day, reference, a_choice = stage_a(e, v_lat, w0, operating, days)
    log(f"  stage A: best {a_choice['best_label']}, selected {a_choice['selected_label']}")
    b_table, b_per_day, _, b_choice = stage_b(e, v_lat, w0, operating, days, a_choice["selected_lam_int"])
    log(f"  stage B: {b_choice['n_specs']} specs, best {b_choice['best_label']}, selected {b_choice['selected_label']}")
    selected = spec_from_row(b_table.set_index("label").loc[b_choice["selected_label"]].to_dict() | {})
    control = vm.VarianceSpec((), "constant", selected.lam_int)
    control_direct = vm.VarianceSpec((), "constant", 0.0)
    per_day = {**a_per_day, **b_per_day}
    verdict_c = paired(per_day[selected.label()], per_day[control.label()], "nlpd")
    verdict_c_crps = paired(per_day[selected.label()], per_day[control.label()], "crps")
    verdict_orig = paired(per_day[selected.label()], reference, "nlpd")
    supported = verdict_c["mean_diff"] < 0 and -verdict_c["mean_diff"] > verdict_c["se"]
    summary = {
        "protocol": __doc__,
        "stage_a": a_choice,
        "stage_b": b_choice,
        "selected_B": selected.as_dict(),
        "control_C": control.as_dict(),
        "control_C_direct": control_direct.as_dict(),
        "cv_B_minus_C_nlpd": verdict_c,
        "cv_B_minus_C_crps": verdict_c_crps,
        "cv_B_minus_original_nlpd": verdict_orig,
        "heteroscedasticity_supported_by_cv": bool(supported),
        "verdict_rule": "B beats C by more than one SE of the paired day-wise LODO NLPD differences",
    }
    return {"stage_a_table": a_table, "stage_b_table": b_table, "per_day": per_day, "reference": reference,
            "summary": summary, "selected": selected, "control": control, "control_direct": control_direct}


def per_day_long(per_day):
    frames = []
    for label, frame in per_day.items():
        frames.append(frame.assign(label=label))
    return pd.concat(frames, ignore_index=True)


def fold_coefficients(spec, e, v_lat, w0, operating, days, bus_ids):
    """Coefficients of ``spec`` fitted in each LODO fold and on all days (stability)."""
    Z = vm.feature_tensor(spec.features, operating, v_lat)
    frames = []
    for day in list(np.unique(days)) + [None]:
        train = np.ones(len(days), bool) if day is None else days != day
        model = vm.ResidualVarianceModel(spec).fit(e[train], v_lat[train], w0, Z[train])
        table, _ = model.coefficients(bus_ids)
        frames.append(table.assign(fold="all_days" if day is None else f"without_day_{int(day)}"))
    return pd.concat(frames, ignore_index=True)


def learning_curve(specs, e, v_lat, w0, operating, days):
    """Fit on every subset of m = 1..n-1 variance-model days, score on the remaining days."""
    unique = list(np.unique(days))
    rows = []
    for name, spec in specs.items():
        Z = vm.feature_tensor(spec.features, operating, v_lat)
        for m in range(1, len(unique)):
            for subset in itertools.combinations(unique, m):
                train = np.isin(days, subset)
                test = ~train
                if spec.structure == "constant" and math.isinf(spec.lam_int):
                    w = np.broadcast_to(w0[None, :], e[test].shape)
                else:
                    model = vm.ResidualVarianceModel(spec).fit(e[train], v_lat[train], w0, Z[train])
                    w = model.residual_variance(w0, Z[test])
                nlpd, crps = vm.score_rows(e[test], v_lat[test], w)
                for day in np.unique(days[test]):
                    rows_day = days[test] == day
                    rows.append({"model": name, "label": spec.label(), "n_training_days": m,
                                 "training_days": ",".join(str(int(d)) for d in subset), "scored_day": int(day),
                                 "nlpd": float(nlpd[rows_day].mean()), "crps": float(crps[rows_day].mean())})
    return pd.DataFrame(rows)


def conditional_bias(e, operating, days, names=("p_sum", "q_sum", "v_mean", "v_spread", "p_min")):
    """Out-of-day (LODO) share of the squared error explained by a linear conditional mean of the error.

    Per bus, ``e_it ~ a_i + b_i^T z_t`` is fitted on four days and evaluated on
    the fifth. A positive share means the fixed GP mean has a systematic,
    operating-condition-dependent bias that a variance model can only absorb
    as extra variance.
    """
    Z = np.column_stack([np.asarray(operating[n], float) for n in names])
    rows = []
    for day in np.unique(days):
        tr, te = days != day, days == day
        mu, sd = Z[tr].mean(axis=0), Z[tr].std(axis=0)
        A_tr = np.column_stack([np.ones(tr.sum()), (Z[tr] - mu) / sd])
        A_te = np.column_stack([np.ones(te.sum()), (np.clip(Z[te], Z[tr].min(0), Z[tr].max(0)) - mu) / sd])
        coef, *_ = np.linalg.lstsq(A_tr, e[tr], rcond=None)
        fitted = A_te @ coef
        intercept_only = np.broadcast_to(e[tr].mean(axis=0)[None, :], e[te].shape)
        rows.append({"held_out_day": int(day), "mse": float(np.mean(e[te] ** 2)),
                     "mse_after_intercept_only": float(np.mean((e[te] - intercept_only) ** 2)),
                     "mse_after_linear_conditional_mean": float(np.mean((e[te] - fitted) ** 2)),
                     "in_sample_r2_pooled": float(1 - np.mean((e[tr] - A_tr @ coef) ** 2) / np.mean(e[tr] ** 2))})
    frame = pd.DataFrame(rows)
    frame["share_explained_out_of_day"] = 1 - frame["mse_after_linear_conditional_mean"] / frame["mse"]
    return frame
