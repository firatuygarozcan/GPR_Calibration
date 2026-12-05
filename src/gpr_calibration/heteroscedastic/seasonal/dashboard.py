"""Interactive dashboard of the four-season experiment (multi-file, no network access, no libraries).

``build(root)`` writes ``results/heteroscedastic_seasonal/dashboard/``:

* ``index.html`` -- page and JavaScript (drawn client-side as SVG);
* ``data/overview.js`` -- cross-season tables (primary endpoint, pooled
  analyses, selected models, original-vs-corrected winter);
* ``data/<season>.js`` -- one season's per-step arrays and tables, loaded on
  demand when the season is selected.

Per-step arrays are little-endian base64: mean - 1 and error as float32; the
latent variance (log10) and the log multiplier of B as uint16 on fixed
ranges (resolution 1.7e-4 decades and 1.2e-4 nats; the quantization is
stated in the page). The original winter dashboard
(``results/heteroscedastic/winter/dashboard.html``) is not changed; the page
links to it and labels the two experiments.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths, protocol

A, B, C, D1, D2 = ("A_homoscedastic", "B_heteroscedastic", "C_constant_refit", "D1_cv_best", "D2_variance_matched_B")
LOG10_VLAT_RANGE = (-16.0, -5.0)
LOGM_RANGE = (-4.0, 4.0)


def _f32(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _u16(a, lo, hi):
    q = np.round((np.clip(a, lo, hi) - lo) / (hi - lo) * 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def _records(frame, digits=7):
    out = []
    for rec in frame.to_dict("records"):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, (float, np.floating)):
                clean[k] = None if not np.isfinite(v) else float(f"{float(v):.{digits}g}")
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (bool, np.bool_)):
                clean[k] = bool(v)
            else:
                clean[k] = v if isinstance(v, (int, str)) or v is None else str(v)
        out.append(clean)
    return out


def _js(name, payload):
    return f"window.SEASONAL = window.SEASONAL || {{}};\nwindow.SEASONAL[{json.dumps(name)}] = " + \
        json.dumps(payload, separators=(",", ":")) + ";\n"


def season_payload(root, season):
    d = paths.evaluation_directory(season, root)
    record = json.loads((paths.development_directory(season, root) / "frozen_models.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    pred = pd.read_parquet(d / "test_predictions.parquet").sort_values(["simbench_step", "bus"])
    buses = record["bus_order"]
    nb = len(buses)
    steps = pred["simbench_step"].to_numpy()[::nb]
    if not (pred["bus"].to_numpy().reshape(-1, nb) == np.asarray(buses)[None, :]).all():
        raise RuntimeError("Unexpected bus order in the predictions.")
    w0 = np.asarray(record["gp"]["w0_physical"], float)
    wA = pred["w_A"].to_numpy(float).reshape(-1, nb)
    wB = pred["w_B"].to_numpy(float).reshape(-1, nb)
    wC = pred["w_C"].to_numpy(float).reshape(-1, nb)
    if np.ptp(wC, axis=0).max() > 1e-6 * wC.max():
        raise RuntimeError("C is expected to be constant per bus.")
    cond = pd.read_parquet(d / "operating_conditions.parquet").set_index("simbench_step").loc[steps]
    day_col = pred["day_of_year"].to_numpy()[::nb]
    step_in_day = pred["step_in_day"].to_numpy()[::nb]
    timestamps = pred["timestamp"].to_numpy()[::nb]
    days = []
    for day in pd.unique(day_col):
        idx = np.flatnonzero(day_col == day)
        days.append({"day": int(day), "date": str(timestamps[idx[0]])[:10], "offset": int(idx[0]), "n": int(idx.size)})
    by_bus = pd.read_csv(d / "metrics_by_bus.csv")
    names = by_bus.drop_duplicates("bus").set_index("bus")["simbench_name"].to_dict()
    measured = set(int(b) for b in by_bus.loc[by_bus["measured_flag"], "bus"])
    zi = set(record["zero_injection_buses"])
    bus_rows = [{"bus": int(b), "name": names.get(int(b), ""), "measured": int(b) in measured, "zi": int(b) in zi}
                for b in buses]
    keep_scopes = list(protocol.SCOPES)
    tables = {}
    t = pd.read_csv(d / "metrics_daily.csv")
    tables["daily"] = _records(t[t["scope"].isin(keep_scopes)][["configuration", "scope", "day_of_year", "nlpd", "crps",
                                                                "coverage_95", "mean_interval_width_95", "z_rms",
                                                                "rmse"]])
    t = pd.read_csv(d / "metrics_pooled.csv")
    tables["pooled"] = _records(t[["configuration", "scope", "mae", "rmse", "nlpd", "crps", "coverage_50", "coverage_90",
                                   "coverage_95", "mean_interval_width_95", "z_rms", "mean_variance"]])
    t = pd.read_csv(d / "contrasts_daily_inference.csv")
    tables["contrasts"] = _records(t[["configuration_a", "configuration_b", "scope", "score", "mean_difference",
                                      "hac_se", "p_value", "ci95_low", "ci95_high", "days_negative", "days_positive",
                                      "lag1_autocorrelation", "effective_n_days"]])
    t = pd.read_csv(d / "contrasts_by_condition.csv")
    tables["cond_contrasts"] = _records(t[["condition", "bin", "scope", "configuration_a", "configuration_b", "score",
                                           "n_timesteps", "n_days_with_steps", "mean_difference", "ci95_low",
                                           "ci95_high"]])
    t = pd.read_csv(d / "metrics_by_condition.csv")
    tables["cond_metrics"] = _records(t[t["configuration"].isin([A, B, C, D2])][[
        "condition", "bin", "scope", "configuration", "n_timesteps", "n_days", "nlpd", "crps", "coverage_95",
        "mean_interval_width_95", "z_rms", "rmse", "mean_log_multiplier_vs_A"]])
    t = pd.read_csv(d / "contrasts_by_bus.csv")
    tables["bus_contrasts"] = _records(t[["configuration_a", "configuration_b", "score", "bus", "measured_flag",
                                          "mean_difference", "ci95_low", "ci95_high", "p_value"]])
    tables["bus_metrics"] = _records(by_bus[by_bus["configuration"].isin([A, B, C, D2])][[
        "configuration", "bus", "nlpd", "crps", "coverage_95", "mean_interval_width_95", "z_rms", "rmse"]])
    t = pd.read_csv(d / "multipliers.csv")
    tables["multipliers"] = _records(t)
    tables["mult_hour"] = _records(pd.read_csv(d / "multiplier_by_hour.csv"))
    tables["input_dependence"] = _records(pd.read_csv(d / "input_dependence_check.csv"))
    t = pd.read_csv(d / "reliability.csv")
    tables["reliability"] = _records(t[t["configuration"].isin([A, B, C, D2])])
    t = pd.read_csv(d / "error_vs_uncertainty_binned.csv")
    tables["eu_binned"] = _records(t[t["configuration"].isin([A, B, C, D2])])
    tables["eu_corr"] = _records(pd.read_csv(d / "error_vs_uncertainty_correlations.csv"))
    tables["components"] = _records(pd.read_csv(d / "variance_components_and_residuals.csv"))
    hist_edges = np.linspace(-2.0, 2.0, 41)
    logm = np.log2(wB / wA)
    tables["mult_hist"] = {"edges": hist_edges.tolist(),
                           "counts": np.histogram(np.clip(logm, -2, 2), bins=hist_edges)[0].tolist()}
    models = {}
    for name in (B, C, D1):
        m = record["models"][name]
        models[name] = {"label": m["spec"]["label"], "features": m["spec"]["features"],
                        "gamma": m["gamma"], "mean_c": float(np.mean(m["intercept_c"]))}
    return {
        "season": season, "buses": bus_rows, "days": days, "steps_total": int(len(steps)),
        "w_a": w0.tolist(), "w_c": wC[0].tolist(), "kappa": summary["kappa_D2"],
        "arrays": {
            "mean_minus_1": _f32(pred["mean"].to_numpy(float) - 1.0),
            "err": _f32((pred["y_true"] - pred["mean"]).to_numpy(float)),
            "log10_vlat": _u16(np.log10(np.maximum(pred["v_lat"].to_numpy(float), 1e-16)), *LOG10_VLAT_RANGE),
            "logm_b": _u16(np.log(wB / wA).ravel(), *LOGM_RANGE),
        },
        "step": {"hour": (step_in_day / 4.0).round(2).tolist(),
                 "load": cond["true_total_load_mw"].round(5).tolist(),
                 "pv": cond["true_pv_generation_mw"].round(5).tolist(),
                 "trafo_p": cond["true_trafo_p_hv_mw"].round(5).tolist(),
                 "vmin": cond["true_min_vm_pu"].round(6).tolist()},
        "summary": {k: summary[k] for k in ("n_days", "checks", "kappa_D2", "selected", "primary", "input_dependence",
                                             "representative_days", "reverse_flow_steps_trafo",
                                             "reverse_flow_steps_aggregated", "feature_clipped_fraction")},
        "models": models, "verdict": record["selection_summary"]["verdict"],
        "development": {"n_classes": record["selection_summary"]["n_classes"],
                        "n_within_one_se": record["selection_summary"]["n_within_one_se"],
                        "lam_int_star": record["selection_summary"]["stage_a_lam_int_star"],
                        "variance_model_days": record["variance_model_days"]},
        "tables": tables,
        "quantization": {"log10_vlat": LOG10_VLAT_RANGE, "logm_b": LOGM_RANGE},
    }


def overview_payload(root):
    o = paths.overall_directory(root)
    payload = {"primary": _records(pd.read_csv(o / "primary_endpoint.csv")),
               "pooled": _records(pd.read_csv(o / "pooled_primary.csv")),
               "models": _records(pd.read_csv(o / "cross_season_models.csv")),
               "contrasts": _records(pd.read_csv(o / "contrasts_all_seasons.csv").query("scope == 'all_predicted_buses'")[
                   ["season", "configuration_a", "configuration_b", "score", "mean_difference", "ci95_low", "ci95_high",
                    "p_value"]]),
               "protocol": {"version": protocol.PROTOCOL_VERSION, "hash": protocol.protocol_hash()}}
    if (o / "winter_original_vs_corrected_metrics.csv").exists():
        payload["winter_metrics"] = _records(pd.read_csv(o / "winter_original_vs_corrected_metrics.csv")[
            ["variant", "nlpd", "crps", "coverage_95", "mean_interval_width_95", "z_rms", "rmse"]])
        payload["winter_tests"] = _records(pd.read_csv(o / "winter_original_vs_corrected_tests.csv")[
            ["variant_a", "variant_b", "score", "mean_difference", "ci95_low", "ci95_high", "p_value"]])
        payload["winter_note"] = json.loads((o / "winter_original_vs_corrected.json").read_text(encoding="utf-8"))
    manifest = o / "evaluation_manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        payload["freeze_commit"] = m["freeze"]["freeze_commit"]
    return payload


def build(root=None, log=print):
    from ...config import RESULTS_ROOT
    root = RESULTS_ROOT if root is None else root
    out = paths.results_root(root) / "dashboard"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "overview.js").write_text(_js("overview", overview_payload(root)), encoding="utf-8")
    for season in protocol.SEASONS:
        (out / "data" / f"{season}.js").write_text(_js(season, season_payload(root, season)), encoding="utf-8")
        log(f"dashboard data: {season}")
    (out / "index.html").write_text(Path(__file__).with_name("dashboard_template.html").read_text(encoding="utf-8"),
                                    encoding="utf-8")
    return out / "index.html"
