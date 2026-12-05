"""Self-contained interactive HTML dashboard of the heteroscedasticity experiment.

``build_dashboard(out)`` reads the exported results (predictions, metrics,
features) and writes ``<out>/dashboard.html``: one file, no network access, no
external libraries. Large per-step arrays are embedded as little-endian
float32 base64 strings; everything is drawn client-side as SVG.

Views
-----
* daily prediction of a selectable bus and day (test or variance-model day):
  ground truth, GP mean and the 95 % intervals of A and B (C optional), plus a
  residual view (truth - mean against +-1.96 sigma);
* variance decomposition: v_lat, w_i (A), w_i(x) (B) and the totals, in
  absolute terms and as the latent share of the total;
* binned observed RMSE against predicted RMS sigma of the selected bus over all
  test days, and a day x hour heat map of sigma_B/sigma_A or z^2;
* aggregate diagnostics on the test days: per-bus metrics and residual
  variances, day-wise score differences / coverage / width, conditional
  metrics by operating condition, coverage deviation by nominal level,
  standardized-residual histograms and the variance multiplier against its
  feature.

Buses are labelled ``pandapower index | SimBench name | role``. Every chart has
a hover tooltip and a table view; light and dark palettes are the reference
palette's selected steps (categorical slots 1-3, validated all-pairs).
"""

from __future__ import annotations

import base64
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

A0, A, B, C = "A0_homoscedastic_original_inputs", "A_homoscedastic", "B_heteroscedastic", "C_constant_refit"
STEPS_PER_DAY = 96
SCOPES = ("all_predicted_buses", "measured", "unmeasured", "zero_injection", "zero_injection_measured",
          "zero_injection_unmeasured")
POOLED_METRICS = ("mae", "rmse", "nlpd", "crps", "coverage_50", "coverage_90", "coverage_95",
                  "mean_interval_width_95", "z_rms")


def _b64(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def _records(frame, columns, digits=8):
    rows = []
    for row in frame[list(columns)].itertuples(index=False):
        rec = {}
        for col, val in zip(columns, row):
            if isinstance(val, (float, np.floating)):
                rec[col] = None if not np.isfinite(val) else float(f"{float(val):.{digits}g}")
            elif isinstance(val, (bool, np.bool_)):
                rec[col] = bool(val)
            elif isinstance(val, (int, np.integer)):
                rec[col] = int(val)
            else:
                rec[col] = str(val)
        rows.append(rec)
    return rows


def _role(measured, zi):
    text = "measured" if measured else "unmeasured"
    return f"{text}, zero-injection" if zi else text


def build_payload(out):
    out = Path(out)
    frames = []
    for name, dataset in (("variance_model_predictions", "variance_model"), ("test_predictions", "test")):
        part = pd.read_parquet(out / "predictions" / f"{name}.parquet")
        part["dataset"] = dataset
        frames.append(part)
    pred = pd.concat(frames, ignore_index=True)
    pred = pred.sort_values(["dataset", "day_of_year", "step_in_day", "bus"],
                            key=lambda s: s.map({"variance_model": 0, "test": 1}) if s.name == "dataset" else s,
                            kind="stable").reset_index(drop=True)

    bus_order = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["bus_order"]
    targets = [int(b["bus"]) for b in bus_order]
    n_bus = len(targets)
    first = pred.iloc[:n_bus]
    if first["bus"].astype(int).tolist() != targets:
        raise RuntimeError("Prediction bus order differs from the manifest bus order.")
    day_keys = pred[["dataset", "day_of_year"]].drop_duplicates().itertuples(index=False)
    day_keys = [(str(d), int(doy)) for d, doy in day_keys]
    n_rows = len(day_keys) * STEPS_PER_DAY * n_bus
    if len(pred) != n_rows:
        raise RuntimeError("Every day must have exactly 96 quarter-hour steps for every bus.")
    steps = pred["step_in_day"].to_numpy().reshape(-1, n_bus)
    if not (steps == steps[:, :1]).all() or not (steps[:, 0].reshape(-1, STEPS_PER_DAY)
                                                    == np.arange(STEPS_PER_DAY)[None, :]).all():
        raise RuntimeError("Unexpected step layout in the predictions.")

    mean = pred["mean"].to_numpy(np.float64)
    err = pred["y_true"].to_numpy(np.float64) - mean
    v_lat = pred["v_latent"].to_numpy(np.float64)
    w_a = pred["w_A"].to_numpy(np.float64).reshape(-1, n_bus)
    w_b = pred["w_B"].to_numpy(np.float64).reshape(-1, n_bus)
    w_c = pred["w_C"].to_numpy(np.float64).reshape(-1, n_bus)
    for name, arr in (("w_A", w_a), ("w_C", w_c)):
        if not np.allclose(arr, arr[:1], rtol=1e-9, atol=0):
            raise RuntimeError(f"{name} is expected to be constant over time for every bus.")
    ratio = w_b / w_a
    shared = bool(np.allclose(ratio, ratio[:, :1], rtol=1e-6, atol=0))
    if shared:
        wb_mode, wb_array = "per_step_multiplier", ratio[:, 0]
    else:
        wb_mode, wb_array = "full", w_b.ravel()

    # features and ground-truth operating conditions, aligned on (day, step)
    step_index = pred.iloc[::n_bus][["dataset", "day_of_year", "simbench_step"]].reset_index(drop=True)
    feats, conds = [], []
    for ds, prefix in (("variance_model", "calibration"), ("test", "test")):
        feats.append(pd.read_parquet(out / "features" / f"{prefix}_features.parquet").assign(dataset=ds))
        conds.append(pd.read_parquet(out / "features" / f"{prefix}_ground_truth_conditions.parquet").assign(dataset=ds))
    feats = step_index.merge(pd.concat(feats), on=["dataset", "day_of_year", "simbench_step"], how="left",
                             validate="one_to_one")
    conds = step_index.merge(pd.concat(conds), on=["dataset", "day_of_year", "simbench_step"], how="left",
                             validate="one_to_one")
    if feats["v_mean"].isna().any() or conds["true_total_load_mw"].isna().any():
        raise RuntimeError("Missing features or conditions for some steps.")

    frozen = json.loads((out / "selection" / "frozen_specification.json").read_text(encoding="utf-8"))
    fit = json.loads((out / "variance_model" / "fit_results.json").read_text(encoding="utf-8"))
    spec_b = frozen["B"]
    feature_names = list(spec_b["features"])
    curve_feature = feature_names[0] if feature_names else "v_mean"
    clip = None
    if feature_names and fit[B].get("feature_low") is not None:
        j = feature_names.index(curve_feature)
        clip = [float(fit[B]["feature_low"][j]), float(fit[B]["feature_high"][j])]

    days = []
    for i, (ds, doy) in enumerate(day_keys):
        block = conds.iloc[i * STEPS_PER_DAY:(i + 1) * STEPS_PER_DAY]
        days.append({
            "day": doy, "dataset": ds, "date": (date(2016, 1, 1) + timedelta(days=doy - 1)).isoformat(),
            "mean_load_mw": round(float(block["true_total_load_mw"].mean()), 5),
            "max_pv_mw": round(float(block["true_pv_generation_mw"].max()), 5),
            "reverse_steps": int(block["reverse_power_flow"].sum()),
            "min_vm_pu": round(float(block["true_min_vm_pu"].min()), 5),
        })

    buses = []
    for pos, b in enumerate(bus_order):
        buses.append({"pos": pos, "bus": int(b["bus"]), "name": b["simbench_name"], "measured": bool(b["measured"]),
                      "zi": bool(b["zero_injection"]), "role": _role(b["measured"], b["zero_injection"])})

    # defaults: the same fixed rules as the static figures
    from .figures import load, representative_selection

    fpred, fcond, _ = load(out)
    rep_buses, rep_days = representative_selection(fpred, fcond, out)
    default_bus = next(b["pos"] for b in buses if b["bus"] == rep_buses[1][1])
    default_day = next(i for i, d in enumerate(days) if d["dataset"] == "test" and d["day"] == rep_days[0][1])

    metrics = out / "metrics"
    pooled = pd.read_csv(metrics / "pooled_metrics.csv")
    pooled = pooled[pooled["dataset"] == "test"]
    paired = pd.read_csv(metrics / "paired_day_tests.csv")
    bus_metrics = pd.read_csv(metrics / "bus_metrics.csv")
    daily = pd.read_csv(metrics / "daily_metrics.csv")
    daily = daily[(daily["dataset"] == "test") & daily["configuration"].isin([A, B, C])]
    conditional = pd.read_csv(metrics / "conditional_metrics.csv")
    reliability = pd.read_csv(metrics / "reliability.csv")
    selection = json.loads((out / "selection" / "selection_summary.json").read_text(encoding="utf-8"))

    return {
        "meta": {
            "season": "winter",
            "quantity": "|V| (vm_pu)",
            "spec_b": spec_b["label"],
            "spec_c": frozen["C"]["label"],
            "spec_hash": frozen.get("sha256_16"),
            "variance_model_days": frozen["variance_model_days"],
            "n_test_days": sum(d["dataset"] == "test" for d in days),
            "wb_mode": wb_mode,
            "curve_feature": curve_feature,
            "clip_range": clip,
            "selection_note": selection.get("note_on_C", ""),
        },
        "buses": buses,
        "days": days,
        "steps_per_day": STEPS_PER_DAY,
        "defaults": {"bus_pos": int(default_bus), "day_index": int(default_day)},
        "arrays": {"mean_minus_1": _b64(mean - 1.0), "err": _b64(err), "v_lat": _b64(v_lat), "w_b": _b64(wb_array),
                   "feature": _b64(feats[curve_feature].to_numpy(np.float64))},
        "w_a": [float(v) for v in w_a[0]],
        "w_c": [float(v) for v in w_c[0]],
        "pooled": _records(pooled, ["configuration", "scope"] + list(POOLED_METRICS)),
        "paired": _records(paired, ["configuration_a", "configuration_b", "scope", "score",
                                    "mean_day_difference_a_minus_b", "bootstrap_ci_low", "bootstrap_ci_high",
                                    "t_test_p", "wilcoxon_p", "n_days", "days_a_lower"]),
        "bus_metrics": _records(bus_metrics[bus_metrics["configuration"].isin([A, B, C])],
                                ["configuration", "bus", "rmse", "nlpd", "crps", "coverage_95",
                                 "mean_interval_width_95", "z_rms"]),
        "daily": _records(daily, ["configuration", "scope", "day_of_year", "nlpd", "crps", "coverage_95",
                                  "mean_interval_width_95", "z_rms", "rmse"]),
        "conditional": _records(conditional[conditional["configuration"].isin([A, B, C])],
                                ["configuration", "condition", "bin", "scope", "n_timesteps", "n_days", "nlpd",
                                 "crps", "coverage_95", "mean_interval_width_95", "z_rms"]),
        "reliability": _records(reliability[reliability["configuration"].isin([A, B, C])],
                                ["configuration", "scope", "nominal", "observed"]),
    }


def build_dashboard(out):
    out = Path(out)
    payload = build_payload(out)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    path = out / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heteroscedastic |V| uncertainty, winter: dashboard</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --ring: rgba(11,11,11,0.10); --hover: rgba(11,11,11,0.05);
  --cA: #257de0; --cB: #f47230; --cC: #00b894; --cA0: #9c9c9c; --truth: #191919; --meanline: #666666;
  --div0: #0f4a96; --div1: #519ced; --divm: #efefef; --div3: #f07a7b; --div4: #a32b2c;
  --sel: #191919;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --axis: #474747;
    --ring: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
    --cA: #338ced; --cB: #e76624; --cC: #00a888; --cA0: #7a7a7a; --truth: #efefef; --meanline: #9c9c9c;
    --div0: #9dc8f7; --div1: #2370cd; --divm: #383838; --div3: #c94a4b; --div4: #f4a3a3;
    --sel: #efefef;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --axis: #474747;
  --ring: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
  --cA: #338ced; --cB: #e76624; --cC: #00a888; --cA0: #7a7a7a; --truth: #efefef; --meanline: #9c9c9c;
  --div0: #9dc8f7; --div1: #2370cd; --divm: #383838; --div3: #c94a4b; --div4: #f4a3a3;
  --sel: #efefef;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1440px; margin: 0 auto; padding: 20px 24px 48px; }
h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 16px; font-weight: 600; margin: 28px 0 10px; }
p.lede { color: var(--ink2); margin: 0 0 14px; max-width: 1100px; }
.top { display: flex; justify-content: space-between; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
.seg { display: inline-flex; border: 1px solid var(--ring); border-radius: 8px; overflow: hidden; background: var(--surface); }
.seg button { border: 0; background: transparent; color: var(--ink2); padding: 6px 12px; font: inherit; cursor: pointer; }
.seg button[aria-pressed="true"] { color: var(--ink); background: var(--hover); font-weight: 600; }
.filters { display: flex; flex-wrap: wrap; gap: 12px 18px; align-items: flex-end; background: var(--surface); border: 1px solid var(--ring);
  border-radius: 10px; padding: 12px 14px; margin: 10px 0 6px; position: sticky; top: 0; z-index: 5; }
.filters label { display: flex; flex-direction: column; font-size: 12px; color: var(--ink2); gap: 3px; }
select, .filters button { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--axis); border-radius: 6px; padding: 5px 8px; }
.filters button { cursor: pointer; }
.chk { flex-direction: row !important; align-items: center; gap: 6px !important; font-size: 13px !important; color: var(--ink) !important; }
.dayinfo { font-size: 12.5px; color: var(--ink2); margin: 4px 2px 10px; min-height: 18px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 14px; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 12px 14px 10px; position: relative; min-width: 0; }
.card h3 { font-size: 14px; font-weight: 600; margin: 0; }
.card .sub { font-size: 12px; color: var(--ink2); margin: 2px 0 6px; }
.card .head { display: flex; justify-content: space-between; gap: 10px; align-items: flex-start; }
.card .ctl { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; justify-content: flex-end; }
.card .ctl select { font-size: 12px; padding: 3px 6px; }
.tbtn { font: inherit; font-size: 12px; color: var(--ink2); background: transparent; border: 1px solid var(--ring); border-radius: 6px; padding: 3px 8px; cursor: pointer; white-space: nowrap; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink2); margin: 0 0 4px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { flex: none; }
svg.chart { display: block; width: 100%; overflow: visible; }
svg text { fill: var(--ink2); font-size: 11px; font-variant-numeric: tabular-nums; }
.tip { position: absolute; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--ring);
  box-shadow: 0 4px 14px rgba(0,0,0,0.12); border-radius: 8px; padding: 7px 9px; font-size: 12px; line-height: 1.4; z-index: 10;
  display: none; min-width: 160px; max-width: 320px; }
.tip .t { font-weight: 600; margin-bottom: 3px; }
.tip .r { display: flex; justify-content: space-between; gap: 12px; }
.tip .r .k { display: inline-flex; align-items: center; gap: 6px; color: var(--ink2); }
.tip .r .v { font-variant-numeric: tabular-nums; }
.tip .sw { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
.tablewrap { display: none; max-height: 320px; overflow: auto; margin-top: 8px; border-top: 1px solid var(--grid); }
.tablewrap.open { display: block; }
table { border-collapse: collapse; font-size: 12px; width: 100%; }
th, td { padding: 4px 8px; text-align: right; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; white-space: nowrap; }
th { position: sticky; top: 0; background: var(--surface); color: var(--ink2); font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
.summary td.best { font-weight: 700; }
.note { font-size: 12px; color: var(--ink2); margin-top: 6px; }
.notes { font-size: 12.5px; color: var(--ink2); max-width: 1100px; }
.notes li { margin: 3px 0; }
.sumgrid { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(360px, 1fr); gap: 14px; }
@media (max-width: 900px) { .sumgrid { grid-template-columns: 1fr; } .grid { grid-template-columns: 1fr; } }
.kv { font-size: 13px; }
.kv div { display: flex; justify-content: space-between; gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--grid); }
.kv div span:last-child { font-variant-numeric: tabular-nums; text-align: right; }
.focus-ring:focus-visible, button:focus-visible, select:focus-visible { outline: 2px solid var(--cA); outline-offset: 2px; }
</style>
</head>
<body>
<main>
  <div class="top">
    <div>
      <h1>Input-dependent heteroscedastic uncertainty: winter |V|</h1>
      <p class="lede">Same per-output-noise GP for A, B and C (identical means and latent variances v<sub>lat</sub>). The
        configurations differ only in the residual variance: A keeps the learned constant w<sub>i</sub>; B replaces it by
        w<sub>i</sub>(x) = w<sub>i</sub>·exp(f(x)), fitted on the 5 variance-model days only; C re-estimates a constant
        on those 5 days (control). Predictive variance = v<sub>lat</sub> + w. No calibration scaling, no cross-bus
        correlation.</p>
    </div>
    <div class="seg" role="group" aria-label="Colour theme">
      <button type="button" data-theme-set="auto" aria-pressed="true">Auto</button>
      <button type="button" data-theme-set="light" aria-pressed="false">Light</button>
      <button type="button" data-theme-set="dark" aria-pressed="false">Dark</button>
    </div>
  </div>

  <div class="sumgrid">
    <div class="card">
      <div class="head"><div><h3>Pooled test metrics</h3><div class="sub" id="sum-sub"></div></div>
        <div class="ctl"><select id="sum-scope" aria-label="Scope of the pooled metrics"></select></div></div>
      <div style="overflow:auto"><table class="summary" id="sum-table"></table></div>
      <div class="note">Bold: best of the four in that column (lowest score, coverage closest to nominal). A0 uses the
        original 39 inputs (different mean); A, B, C share the zero-injection GP.</div>
    </div>
    <div class="card">
      <h3>Day-level paired comparison (test days)</h3>
      <div class="sub">Mean over days of the daily score difference, 95 % bootstrap interval over days</div>
      <div style="overflow:auto"><table id="paired"></table></div>
      <div class="note" id="spec-note"></div>
    </div>
  </div>

  <div class="filters" role="group" aria-label="Selection">
    <label>Bus (pandapower index | SimBench name | role)
      <select id="bus-select"></select></label>
    <label>Day
      <select id="day-select"></select></label>
    <button type="button" id="day-prev" aria-label="Previous day">◀ day</button>
    <button type="button" id="day-next" aria-label="Next day">day ▶</button>
    <label class="chk"><input type="checkbox" id="show-c"> show C in the daily views</label>
  </div>
  <div class="dayinfo" id="dayinfo"></div>

  <div class="grid">
    <div class="card" id="card-pred">
      <div class="head"><div><h3>Daily prediction</h3><div class="sub" id="pred-sub">|V| in p.u.; shaded: 95 % predictive intervals (mean ± 1.96 σ)</div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="pred">Table</button></div></div>
      <div class="legend" id="leg-pred"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-res">
      <div class="head"><div><h3>Error against the predictive interval</h3><div class="sub">truth − mean and ± 1.96 σ, in 10⁻³ p.u. (the mean is shared, so only σ differs)</div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="res">Table</button></div></div>
      <div class="legend" id="leg-res"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-dec">
      <div class="head"><div><h3>Variance decomposition (absolute)</h3><div class="sub">variances in 10⁻⁸ p.u.²; total = v<sub>lat</sub> + w</div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="dec">Table</button></div></div>
      <div class="legend" id="leg-dec"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-pct">
      <div class="head"><div><h3>Variance decomposition (share)</h3><div class="sub">latent share v<sub>lat</sub> / (v<sub>lat</sub> + w) in %; the residual share is 100 % minus this</div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="pct">Table</button></div></div>
      <div class="legend" id="leg-pct"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-eu">
      <div class="head"><div><h3>Observed error against predicted uncertainty</h3><div class="sub" id="eu-sub"></div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="eu">Table</button></div></div>
      <div class="legend" id="leg-eu"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-heat">
      <div class="head"><div><h3>Test days × hour</h3><div class="sub" id="heat-sub"></div></div>
        <div class="ctl">
          <select id="heat-metric" aria-label="Heat map quantity">
            <option value="ratio">σ_B / σ_A</option>
            <option value="zA">z² under A</option>
            <option value="zB">z² under B</option>
          </select>
          <select id="heat-scope" aria-label="Heat map buses">
            <option value="bus">selected bus</option>
            <option value="all">mean over all 43 buses</option>
          </select>
          <button class="tbtn" type="button" data-table="heat">Table</button></div></div>
      <div class="legend" id="leg-heat"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
  </div>

  <h2>Aggregate diagnostics on the 61 test days</h2>
  <div class="grid">
    <div class="card" id="card-bus">
      <div class="head"><div><h3>Per-bus metrics</h3><div class="sub">click a bus to select it; ordered by pandapower index</div></div>
        <div class="ctl"><select id="bus-metric" aria-label="Per-bus metric">
          <option value="coverage_95">95 % coverage</option>
          <option value="nlpd">NLPD</option>
          <option value="crps">CRPS (10⁻⁴ p.u.)</option>
          <option value="mean_interval_width_95">95 % width (10⁻³ p.u.)</option>
          <option value="z_rms">z RMS</option>
          <option value="w">residual variance (10⁻⁸ p.u.²)</option>
        </select><button class="tbtn" type="button" data-table="bus">Table</button></div></div>
      <div class="legend" id="leg-bus"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-daily">
      <div class="head"><div><h3>Day-wise comparison</h3><div class="sub" id="daily-sub"></div></div>
        <div class="ctl"><select id="daily-metric" aria-label="Daily score">
          <option value="nlpd">Δ NLPD, B − A</option>
          <option value="crps">Δ CRPS, B − A (10⁻⁶ p.u.)</option>
          <option value="coverage_95">95 % coverage</option>
          <option value="mean_interval_width_95">95 % width (10⁻³ p.u.)</option>
          <option value="z_rms">z RMS</option>
        </select><select id="daily-scope" aria-label="Daily scope"></select>
          <button class="tbtn" type="button" data-table="daily">Table</button></div></div>
      <div class="legend" id="leg-daily"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-cond">
      <div class="head"><div><h3>Conditional metrics by operating condition</h3><div class="sub" id="cond-sub">ground-truth conditions are used only for this stratification, never as model inputs</div></div>
        <div class="ctl"><select id="cond-condition" aria-label="Operating condition"></select>
          <select id="cond-metric" aria-label="Conditional metric">
            <option value="coverage_95">95 % coverage</option>
            <option value="z_rms">z RMS</option>
            <option value="nlpd">NLPD</option>
            <option value="mean_interval_width_95">95 % width (10⁻³ p.u.)</option>
          </select>
          <select id="cond-scope" aria-label="Conditional scope">
            <option value="all_predicted_buses">all buses</option>
            <option value="unmeasured">unmeasured</option>
          </select>
          <button class="tbtn" type="button" data-table="cond">Table</button></div></div>
      <div class="legend" id="leg-cond"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-rel">
      <div class="head"><div><h3>Coverage deviation by nominal level</h3><div class="sub">observed − nominal coverage of central intervals; 0 = calibrated, below 0 = too narrow</div></div>
        <div class="ctl"><select id="rel-scope" aria-label="Reliability scope"></select>
          <button class="tbtn" type="button" data-table="rel">Table</button></div></div>
      <div class="legend" id="leg-rel"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-z">
      <div class="head"><div><h3>Standardized residuals z = (truth − mean)/σ</h3><div class="sub" id="z-sub"></div></div>
        <div class="ctl"><select id="z-scope" aria-label="Standardized residual scope">
          <option value="all_predicted_buses">all 43 buses</option>
          <option value="measured">measured</option>
          <option value="unmeasured">unmeasured</option>
          <option value="zero_injection">zero-injection</option>
          <option value="bus">selected bus</option>
        </select><select id="z-yscale" aria-label="Density scale">
          <option value="lin">linear density</option>
          <option value="log">log density (tails)</option>
        </select><button class="tbtn" type="button" data-table="z">Table</button></div></div>
      <div class="legend" id="leg-z"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
    <div class="card" id="card-mult">
      <div class="head"><div><h3>Residual-variance multiplier of B</h3><div class="sub" id="mult-sub"></div></div>
        <div class="ctl"><button class="tbtn" type="button" data-table="mult">Table</button></div></div>
      <div class="legend" id="leg-mult"></div><div class="plot"></div><div class="tablewrap"></div>
    </div>
  </div>

  <h2>Reading notes</h2>
  <ul class="notes">
    <li>σ is the predictive standard deviation √(v<sub>lat</sub> + w); z = (truth − mean)/σ. NLPD and CRPS are per prediction, averaged; lower is better.</li>
    <li>Variance-model days (5) were used to select and fit B and C; their scores are in-sample. Test days (61) were never used for any choice.</li>
    <li>B keeps the level of w<sub>i</sub> fixed at the GP's learned value (anchored intercept) and only adds an input-dependent shape, so a level mismatch on the test days is not corrected by B.</li>
    <li>Bus labels: pandapower bus index | SimBench bus name | role. Zero-injection buses have P = Q = 0 entered exactly as known inputs.</li>
  </ul>
</main>
<div class="tip" id="tip" role="tooltip"></div>
<script id="payload" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("payload").textContent);
const NB = D.buses.length, SPD = D.steps_per_day, ND = D.days.length;
function f32(b64) {
  const bin = atob(b64), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Float32Array(u.buffer);
}
const MEAN1 = f32(D.arrays.mean_minus_1), ERR = f32(D.arrays.err), VLAT = f32(D.arrays.v_lat);
const WB = f32(D.arrays.w_b), FEAT = f32(D.arrays.feature);
const WB_SHARED = D.meta.wb_mode === "per_step_multiplier";
const CFG = {A: "A_homoscedastic", B: "B_heteroscedastic", C: "C_constant_refit", A0: "A0_homoscedastic_original_inputs"};
const SHORT = {A_homoscedastic: "A homoscedastic", B_heteroscedastic: "B heteroscedastic", C_constant_refit: "C constant refit",
  A0_homoscedastic_original_inputs: "A0 original inputs"};
const VAR = {A_homoscedastic: "--cA", B_heteroscedastic: "--cB", C_constant_refit: "--cC", A0_homoscedastic_original_inputs: "--cA0"};
const SCOPE_LABEL = {all_predicted_buses: "all 43 buses", measured: "measured", unmeasured: "unmeasured", zero_injection: "zero-injection",
  zero_injection_measured: "zero-injection, measured", zero_injection_unmeasured: "zero-injection, unmeasured"};
const Z95 = 1.959963984540054;
const state = {bus: D.defaults.bus_pos, day: D.defaults.day_index, showC: false};
const SVGNS = "http://www.w3.org/2000/svg";

function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
function col(cfg) { return css(VAR[cfg]); }
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function h(tag, text, parent, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  if (parent) parent.appendChild(e);
  return e;
}
function fmt(v, d) { return v === null || v === undefined || !isFinite(v) ? "–" : Number(v).toFixed(d); }
function fmtSig(v, s) { return v === null || !isFinite(v) ? "–" : Number(v).toPrecision(s || 3); }
function busLabel(b) { return b.bus + " | " + b.name + " | " + b.role; }
function dayLabel(d) { return "day " + d.day + " (" + d.date + ")"; }

// ---------------------------------------------------------------- per-step access
function idx(dayIdx, step, pos) { return (dayIdx * SPD + step) * NB + pos; }
function wB(dayIdx, step, pos) {
  return WB_SHARED ? WB[dayIdx * SPD + step] * D.w_a[pos] : WB[idx(dayIdx, step, pos)];
}
function stepRecord(dayIdx, step, pos) {
  const i = idx(dayIdx, step, pos);
  const mean = 1 + MEAN1[i], e = ERR[i], vl = VLAT[i];
  const wa = D.w_a[pos], wb = wB(dayIdx, step, pos), wc = D.w_c[pos];
  return {mean, truth: mean + e, e, vl, wa, wb, wc, sA: Math.sqrt(vl + wa), sB: Math.sqrt(vl + wb), sC: Math.sqrt(vl + wc)};
}
function dayRecords(dayIdx, pos) {
  const out = [];
  for (let s = 0; s < SPD; s++) out.push(stepRecord(dayIdx, s, pos));
  return out;
}
const HOURS = Array.from({length: SPD}, (_, s) => s / 4);
function hhmm(x) { const m = Math.round(x * 60); return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); }

// ---------------------------------------------------------------- scales and axes
function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { hi = lo + 1; }
  const span = hi - lo, step0 = span / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag, step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return {ticks: out, step};
}
function decimals(step) { return Math.max(0, -Math.floor(Math.log10(step) + 1e-9)); }
function frame(container, opt) {
  container.textContent = "";
  const W = Math.max(320, container.clientWidth || 560), H = opt.height || 260;
  const m = Object.assign({l: 56, r: 14, t: 10, b: 34}, opt.margin || {});
  const svg = el("svg", {class: "chart", viewBox: "0 0 " + W + " " + H, height: H, role: "img", "aria-label": opt.aria || ""}, container);
  return {svg, W, H, m, iw: W - m.l - m.r, ih: H - m.t - m.b};
}
function linear(d0, d1, r0, r1) { const k = (r1 - r0) / ((d1 - d0) || 1); const f = v => r0 + (v - d0) * k; f.inv = p => d0 + (p - r0) / k; return f; }
function yAxis(f, y, lo, hi, label, nt, dfix) {
  const {svg, m, iw} = f;
  const t = niceTicks(lo, hi, nt || 5), dd = dfix !== undefined ? dfix : decimals(t.step);
  for (const v of t.ticks) {
    const py = y(v);
    el("line", {x1: m.l, x2: m.l + iw, y1: py, y2: py, stroke: css("--grid"), "stroke-width": 1}, svg);
    const tx = el("text", {x: m.l - 6, y: py + 3.5, "text-anchor": "end"}, svg); tx.textContent = v.toFixed(dd);
  }
  if (label) { const tl = el("text", {x: 12, y: m.t + f.ih / 2, transform: "rotate(-90 12 " + (m.t + f.ih / 2) + ")", "text-anchor": "middle"}, svg); tl.textContent = label; }
}
function xAxisNumeric(f, x, lo, hi, label, ticks, labeler) {
  const {svg, m, ih} = f;
  el("line", {x1: m.l, x2: m.l + f.iw, y1: m.t + ih, y2: m.t + ih, stroke: css("--axis")}, svg);
  for (const v of ticks) {
    const px = x(v);
    el("line", {x1: px, x2: px, y1: m.t + ih, y2: m.t + ih + 4, stroke: css("--axis")}, svg);
    const tx = el("text", {x: px, y: m.t + ih + 16, "text-anchor": "middle"}, svg); tx.textContent = labeler ? labeler(v) : String(v);
  }
  if (label) { const tl = el("text", {x: m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, svg); tl.textContent = label; }
}
function pathD(xs, ys) {
  let d = "";
  for (let i = 0; i < xs.length; i++) d += (i ? "L" : "M") + xs[i].toFixed(1) + "," + ys[i].toFixed(1);
  return d;
}

// ---------------------------------------------------------------- tooltip
const TIP = document.getElementById("tip");
function showTip(evt, title, rows) {
  TIP.textContent = "";
  h("div", title, TIP, "t");
  for (const r of rows) {
    const row = h("div", null, TIP, "r");
    const k = h("span", null, row, "k");
    if (r.color) { const sw = h("span", null, k, "sw"); sw.style.background = r.color; }
    k.appendChild(document.createTextNode(r.k));
    h("span", r.v, row, "v");
  }
  TIP.style.display = "block";
  const pad = 14, tw = TIP.offsetWidth, th = TIP.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + tw > window.innerWidth - 8) x = evt.clientX - tw - pad;
  if (y + th > window.innerHeight - 8) y = evt.clientY - th - pad;
  TIP.style.left = (x + window.scrollX) + "px"; TIP.style.top = (y + window.scrollY) + "px";
}
function hideTip() { TIP.style.display = "none"; }

// ---------------------------------------------------------------- legend
function legend(id, items) {
  const box = document.getElementById(id); box.textContent = "";
  for (const it of items) {
    const s = h("span", null, box);
    const sv = el("svg", {width: 22, height: 10}, s);
    if (it.kind === "band") el("rect", {x: 0, y: 1, width: 22, height: 8, rx: 2, fill: it.color, "fill-opacity": 0.18, stroke: it.color, "stroke-width": 1}, sv);
    else if (it.kind === "dot") el("circle", {cx: 11, cy: 5, r: 4, fill: it.color}, sv);
    else if (it.kind === "ring") el("circle", {cx: 11, cy: 5, r: 3.5, fill: "none", stroke: it.color, "stroke-width": 1.6}, sv);
    else if (it.kind === "bar") el("rect", {x: 6, y: 0, width: 10, height: 10, rx: 2, fill: it.color}, sv);
    else el("line", {x1: 1, x2: 21, y1: 5, y2: 5, stroke: it.color, "stroke-width": it.width || 2, "stroke-dasharray": it.dash || "", "stroke-linecap": "round"}, sv);
    s.appendChild(document.createTextNode(it.label));
  }
}

// ---------------------------------------------------------------- tables
const TABLES = {};
function renderTable(key) {
  const card = document.querySelector('[data-table="' + key + '"]').closest(".card");
  const wrap = card.querySelector(".tablewrap");
  if (!wrap.classList.contains("open") || !TABLES[key]) return;
  const {cols, rows} = TABLES[key]();
  wrap.textContent = "";
  const t = h("table", null, wrap), hr = h("tr", null, h("thead", null, t));
  for (const c of cols) h("th", c, hr);
  const tb = h("tbody", null, t);
  for (const r of rows) { const tr = h("tr", null, tb); for (const v of r) h("td", v, tr); }
}
document.querySelectorAll(".tbtn[data-table]").forEach(btn => {
  btn.setAttribute("aria-expanded", "false");
  btn.addEventListener("click", () => {
    const wrap = btn.closest(".card").querySelector(".tablewrap");
    const open = !wrap.classList.contains("open");
    wrap.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Hide table" : "Table";
    renderTable(btn.dataset.table);
  });
});
function refreshTables() { Object.keys(TABLES).forEach(renderTable); }

// ---------------------------------------------------------------- generic line chart with shared crosshair
const CROSS = [];
function lineChart(card, opt) {
  const plot = document.querySelector(card + " .plot");
  const f = frame(plot, {height: opt.height || 260, aria: opt.aria});
  const {svg, m, iw, ih} = f;
  const xs = opt.x, x = linear(0, 24, m.l, m.l + iw);
  let lo = Infinity, hi = -Infinity;
  for (const s of opt.series) for (const v of s.y) { if (v < lo) lo = v; if (v > hi) hi = v; }
  for (const b of (opt.bands || [])) for (let i = 0; i < xs.length; i++) { lo = Math.min(lo, b.lo[i]); hi = Math.max(hi, b.hi[i]); }
  if (opt.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
  if (opt.floor0 && lo < 0) lo = 0;
  const y = linear(lo, hi, m.t + ih, m.t);
  yAxis(f, y, lo, hi, opt.yLabel, 5, opt.yDec);
  xAxisNumeric(f, x, 0, 24, "hour of day", [0, 3, 6, 9, 12, 15, 18, 21, 24], v => String(v).padStart(2, "0"));
  if (opt.zero) el("line", {x1: m.l, x2: m.l + iw, y1: y(0), y2: y(0), stroke: css("--axis")}, svg);
  const px = xs.map(x);
  for (const b of (opt.bands || [])) {
    const top = px.map((p, i) => p.toFixed(1) + "," + y(b.hi[i]).toFixed(1));
    const bot = px.map((p, i) => p.toFixed(1) + "," + y(b.lo[i]).toFixed(1)).reverse();
    el("polygon", {points: top.concat(bot).join(" "), fill: b.color, "fill-opacity": 0.13, stroke: "none"}, svg);
    el("path", {d: pathD(px, b.hi.map(y)), fill: "none", stroke: b.color, "stroke-width": 1.4, "stroke-linejoin": "round"}, svg);
    el("path", {d: pathD(px, b.lo.map(y)), fill: "none", stroke: b.color, "stroke-width": 1.4, "stroke-linejoin": "round"}, svg);
  }
  for (const s of opt.series) {
    el("path", {d: pathD(px, s.y.map(y)), fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "",
      "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
  }
  const g = el("g", {"pointer-events": "none", visibility: "hidden"}, svg);
  const vline = el("line", {y1: m.t, y2: m.t + ih, stroke: css("--ink2"), "stroke-width": 1, "stroke-dasharray": "3 3"}, g);
  const marks = opt.series.filter(s => !s.nodot).map(s => el("circle", {r: 3.5, fill: s.color, stroke: css("--surface"), "stroke-width": 2}, g));
  const dotted = opt.series.filter(s => !s.nodot);
  function cross(i) {
    if (i === null) { g.setAttribute("visibility", "hidden"); return; }
    g.setAttribute("visibility", "visible");
    vline.setAttribute("x1", px[i]); vline.setAttribute("x2", px[i]);
    dotted.forEach((s, k) => { marks[k].setAttribute("cx", px[i]); marks[k].setAttribute("cy", y(s.y[i])); });
  }
  CROSS.push(cross);
  const hit = el("rect", {x: m.l, y: m.t, width: iw, height: ih, fill: "transparent"}, svg);
  hit.addEventListener("mousemove", evt => {
    const r = svg.getBoundingClientRect(), sx = (evt.clientX - r.left) * f.W / r.width;
    const i = Math.max(0, Math.min(xs.length - 1, Math.round(x.inv(sx) * 4)));
    CROSS.forEach(c => c(i));
    showTip(evt, opt.tipTitle(i), opt.tipRows(i));
  });
  hit.addEventListener("mouseleave", () => { CROSS.forEach(c => c(null)); hideTip(); });
}

// ---------------------------------------------------------------- daily views
function renderDaily() {
  CROSS.length = 0;
  const pos = state.bus, di = state.day, recs = dayRecords(di, pos), b = D.buses[pos], d = D.days[di];
  const cA = col(CFG.A), cB = col(CFG.B), cC = col(CFG.C), ink = css("--truth"), mline = css("--meanline");
  const showC = state.showC;
  const where = b.bus + " | " + b.name + ", " + dayLabel(d);
  // prediction
  const bandsP = [{lo: recs.map(r => r.mean - Z95 * r.sA), hi: recs.map(r => r.mean + Z95 * r.sA), color: cA},
                  {lo: recs.map(r => r.mean - Z95 * r.sB), hi: recs.map(r => r.mean + Z95 * r.sB), color: cB}];
  if (showC) bandsP.push({lo: recs.map(r => r.mean - Z95 * r.sC), hi: recs.map(r => r.mean + Z95 * r.sC), color: cC});
  const legP = [{label: "ground truth", color: ink}, {label: "GP mean (A = B = C)", color: mline, dash: "5 3"},
                {label: "95 % interval A", color: cA, kind: "band"}, {label: "95 % interval B", color: cB, kind: "band"}];
  if (showC) legP.push({label: "95 % interval C", color: cC, kind: "band"});
  legend("leg-pred", legP);
  lineChart("#card-pred", {x: HOURS, bands: bandsP, aria: "Daily |V| prediction for " + where, yLabel: "|V| (p.u.)", yDec: 4,
    series: [{y: recs.map(r => r.mean), color: mline, dash: "5 3", width: 1.6}, {y: recs.map(r => r.truth), color: ink, width: 2}],
    tipTitle: i => hhmm(HOURS[i]) + " · " + where,
    tipRows: i => { const r = recs[i]; const rows = [{k: "truth", v: r.truth.toFixed(5), color: ink}, {k: "mean", v: r.mean.toFixed(5), color: mline},
      {k: "95 % A", v: (r.mean - Z95 * r.sA).toFixed(5) + " – " + (r.mean + Z95 * r.sA).toFixed(5), color: cA},
      {k: "95 % B", v: (r.mean - Z95 * r.sB).toFixed(5) + " – " + (r.mean + Z95 * r.sB).toFixed(5), color: cB}];
      if (showC) rows.push({k: "95 % C", v: (r.mean - Z95 * r.sC).toFixed(5) + " – " + (r.mean + Z95 * r.sC).toFixed(5), color: cC});
      return rows; }});
  // residual
  const bandsR = [{lo: recs.map(r => -Z95 * r.sA * 1e3), hi: recs.map(r => Z95 * r.sA * 1e3), color: cA},
                  {lo: recs.map(r => -Z95 * r.sB * 1e3), hi: recs.map(r => Z95 * r.sB * 1e3), color: cB}];
  if (showC) bandsR.push({lo: recs.map(r => -Z95 * r.sC * 1e3), hi: recs.map(r => Z95 * r.sC * 1e3), color: cC});
  const legR = [{label: "truth − mean", color: ink}, {label: "± 1.96 σ A", color: cA, kind: "band"}, {label: "± 1.96 σ B", color: cB, kind: "band"}];
  if (showC) legR.push({label: "± 1.96 σ C", color: cC, kind: "band"});
  legend("leg-res", legR);
  lineChart("#card-res", {x: HOURS, bands: bandsR, zero: true, aria: "Error and interval half-widths for " + where, yLabel: "10⁻³ p.u.",
    series: [{y: recs.map(r => r.e * 1e3), color: ink, width: 1.8}],
    tipTitle: i => hhmm(HOURS[i]) + " · " + where,
    tipRows: i => { const r = recs[i]; const rows = [{k: "truth − mean", v: (r.e * 1e3).toFixed(3), color: ink},
      {k: "1.96 σ A", v: (Z95 * r.sA * 1e3).toFixed(3) + "   z = " + (r.e / r.sA).toFixed(2), color: cA},
      {k: "1.96 σ B", v: (Z95 * r.sB * 1e3).toFixed(3) + "   z = " + (r.e / r.sB).toFixed(2), color: cB}];
      if (showC) rows.push({k: "1.96 σ C", v: (Z95 * r.sC * 1e3).toFixed(3) + "   z = " + (r.e / r.sC).toFixed(2), color: cC});
      return rows; }});
  // absolute decomposition
  const S = 1e8, lat = css("--ink2");
  legend("leg-dec", [{label: "latent v_lat (A = B)", color: lat, dash: "2 3"}, {label: "residual w_i (A)", color: cA, dash: "6 3"},
    {label: "residual w_i(x) (B)", color: cB, dash: "6 3"}, {label: "total A", color: cA}, {label: "total B", color: cB}]);
  lineChart("#card-dec", {x: HOURS, floor0: true, aria: "Variance decomposition for " + where, yLabel: "10⁻⁸ p.u.²",
    series: [{y: recs.map(r => r.vl * S), color: lat, dash: "2 3", width: 1.8}, {y: recs.map(r => r.wa * S), color: cA, dash: "6 3", width: 1.6},
             {y: recs.map(r => r.wb * S), color: cB, dash: "6 3", width: 1.6}, {y: recs.map(r => (r.vl + r.wa) * S), color: cA},
             {y: recs.map(r => (r.vl + r.wb) * S), color: cB}],
    tipTitle: i => hhmm(HOURS[i]) + " · " + where,
    tipRows: i => { const r = recs[i]; return [{k: "latent v_lat", v: (r.vl * S).toFixed(2), color: lat},
      {k: "residual w_i (A)", v: (r.wa * S).toFixed(2), color: cA}, {k: "residual w_i(x) (B)", v: (r.wb * S).toFixed(2) + "  ×" + (r.wb / r.wa).toFixed(3), color: cB},
      {k: "total A", v: ((r.vl + r.wa) * S).toFixed(2), color: cA}, {k: "total B", v: ((r.vl + r.wb) * S).toFixed(2), color: cB}]; }});
  // share
  legend("leg-pct", [{label: "latent share, A", color: cA}, {label: "latent share, B", color: cB}]);
  lineChart("#card-pct", {x: HOURS, floor0: true, aria: "Latent variance share for " + where, yLabel: "latent share (%)", yDec: 0,
    series: [{y: recs.map(r => 100 * r.vl / (r.vl + r.wa)), color: cA}, {y: recs.map(r => 100 * r.vl / (r.vl + r.wb)), color: cB}],
    tipTitle: i => hhmm(HOURS[i]) + " · " + where,
    tipRows: i => { const r = recs[i], pa = 100 * r.vl / (r.vl + r.wa), pb = 100 * r.vl / (r.vl + r.wb);
      return [{k: "A latent / residual", v: pa.toFixed(1) + " % / " + (100 - pa).toFixed(1) + " %", color: cA},
              {k: "B latent / residual", v: pb.toFixed(1) + " % / " + (100 - pb).toFixed(1) + " %", color: cB}]; }});
  TABLES.pred = () => ({cols: ["time", "truth (p.u.)", "mean (p.u.)", "σ A (10⁻³)", "σ B (10⁻³)", "σ C (10⁻³)", "z A", "z B"],
    rows: recs.map((r, i) => [hhmm(HOURS[i]), r.truth.toFixed(6), r.mean.toFixed(6), (r.sA * 1e3).toFixed(4), (r.sB * 1e3).toFixed(4),
      (r.sC * 1e3).toFixed(4), (r.e / r.sA).toFixed(3), (r.e / r.sB).toFixed(3)])});
  TABLES.res = () => ({cols: ["time", "truth − mean (10⁻³)", "1.96 σ A", "1.96 σ B", "inside A", "inside B"],
    rows: recs.map((r, i) => [hhmm(HOURS[i]), (r.e * 1e3).toFixed(4), (Z95 * r.sA * 1e3).toFixed(4), (Z95 * r.sB * 1e3).toFixed(4),
      Math.abs(r.e) <= Z95 * r.sA ? "yes" : "no", Math.abs(r.e) <= Z95 * r.sB ? "yes" : "no"])});
  TABLES.dec = () => ({cols: ["time", "v_lat", "w_i (A)", "w_i(x) (B)", "w_B / w_A", "total A", "total B"],
    rows: recs.map((r, i) => [hhmm(HOURS[i]), (r.vl * S).toFixed(3), (r.wa * S).toFixed(3), (r.wb * S).toFixed(3), (r.wb / r.wa).toFixed(4),
      ((r.vl + r.wa) * S).toFixed(3), ((r.vl + r.wb) * S).toFixed(3)])});
  TABLES.pct = () => ({cols: ["time", "latent % A", "residual % A", "latent % B", "residual % B"],
    rows: recs.map((r, i) => { const pa = 100 * r.vl / (r.vl + r.wa), pb = 100 * r.vl / (r.vl + r.wb);
      return [hhmm(HOURS[i]), pa.toFixed(2), (100 - pa).toFixed(2), pb.toFixed(2), (100 - pb).toFixed(2)]; })});
}

// ---------------------------------------------------------------- error vs uncertainty (selected bus, all test days)
const TEST_DAYS = D.days.map((d, i) => d.dataset === "test" ? i : -1).filter(i => i >= 0);
function spearman(a, b) {
  const rank = v => { const o = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]); const r = new Float64Array(v.length);
    for (let k = 0; k < o.length;) { let j = k; while (j + 1 < o.length && o[j + 1][0] === o[k][0]) j++; for (let t = k; t <= j; t++) r[o[t][1]] = (k + j) / 2; k = j + 1; } return r; };
  const ra = rank(a), rb = rank(b), n = a.length; let ma = 0, mb = 0; for (let i = 0; i < n; i++) { ma += ra[i]; mb += rb[i]; } ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < n; i++) { const x = ra[i] - ma, y = rb[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb);
}
function binned(sig, e, nb) {
  const o = sig.map((s, i) => i).sort((p, q) => sig[p] - sig[q]), out = [];
  for (let k = 0; k < nb; k++) {
    const lo = Math.floor(k * o.length / nb), hi = Math.floor((k + 1) * o.length / nb);
    let sv = 0, se = 0; for (let t = lo; t < hi; t++) { sv += sig[o[t]] ** 2; se += e[o[t]] ** 2; }
    out.push({rmv: Math.sqrt(sv / (hi - lo)), rmse: Math.sqrt(se / (hi - lo)), n: hi - lo});
  }
  return out;
}
function renderEU() {
  const pos = state.bus, b = D.buses[pos], sA = [], sB = [], e = [], ae = [];
  for (const di of TEST_DAYS) for (let s = 0; s < SPD; s++) { const r = stepRecord(di, s, pos); sA.push(r.sA); sB.push(r.sB); e.push(r.e); ae.push(Math.abs(r.e)); }
  const bA = binned(sA, e, 10), bB = binned(sB, e, 10), rhoA = spearman(sA, ae), rhoB = spearman(sB, ae);
  document.getElementById("eu-sub").textContent = b.bus + " | " + b.name + ": deciles of predicted σ over all " + TEST_DAYS.length +
    " test days; observed RMSE against root-mean predicted variance (RMV), 10⁻³ p.u. Spearman ρ(|e|, σ): A " + rhoA.toFixed(3) + ", B " + rhoB.toFixed(3) + ".";
  const cA = col(CFG.A), cB = col(CFG.B);
  legend("leg-eu", [{label: "A homoscedastic", color: cA}, {label: "B heteroscedastic", color: cB}, {label: "RMSE = RMV (calibrated)", color: css("--ink2"), dash: "4 4", width: 1.2}]);
  const plot = document.querySelector("#card-eu .plot");
  const f = frame(plot, {height: 260, aria: "Binned RMSE against RMV for bus " + b.bus, margin: {l: 56}});
  const all = bA.concat(bB).flatMap(p => [p.rmv * 1e3, p.rmse * 1e3]);
  let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.08 || 0.01; lo = Math.max(0, lo - pad); hi += pad;
  const x = linear(lo, hi, f.m.l, f.m.l + f.iw), y = linear(lo, hi, f.m.t + f.ih, f.m.t);
  yAxis(f, y, lo, hi, "observed RMSE (10⁻³ p.u.)", 5);
  const tx = niceTicks(lo, hi, 6); xAxisNumeric(f, x, lo, hi, "RMV, root-mean predicted variance (10⁻³ p.u.)", tx.ticks, v => v.toFixed(decimals(tx.step)));
  el("line", {x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi), stroke: css("--ink2"), "stroke-width": 1.2, "stroke-dasharray": "4 4"}, f.svg);
  for (const [pts, c, name] of [[bA, cA, "A"], [bB, cB, "B"]]) {
    el("path", {d: pathD(pts.map(p => x(p.rmv * 1e3)), pts.map(p => y(p.rmse * 1e3))), fill: "none", stroke: c, "stroke-width": 2}, f.svg);
    pts.forEach((p, k) => {
      const dot = el("circle", {cx: x(p.rmv * 1e3), cy: y(p.rmse * 1e3), r: 4.5, fill: c, stroke: css("--surface"), "stroke-width": 2}, f.svg);
      const hit = el("circle", {cx: x(p.rmv * 1e3), cy: y(p.rmse * 1e3), r: 11, fill: "transparent"}, f.svg);
      hit.addEventListener("mousemove", evt => showTip(evt, name + ", σ decile " + (k + 1), [{k: "RMV", v: (p.rmv * 1e3).toFixed(4), color: c},
        {k: "observed RMSE", v: (p.rmse * 1e3).toFixed(4)}, {k: "RMSE / RMV", v: (p.rmse / p.rmv).toFixed(3)}, {k: "n", v: String(p.n)}]));
      hit.addEventListener("mouseleave", hideTip);
    });
  }
  TABLES.eu = () => ({cols: ["σ decile", "RMV A", "RMSE A", "RMSE/RMV A", "RMV B", "RMSE B", "RMSE/RMV B"],
    rows: bA.map((p, k) => [String(k + 1), (p.rmv * 1e3).toFixed(4), (p.rmse * 1e3).toFixed(4), (p.rmse / p.rmv).toFixed(3),
      (bB[k].rmv * 1e3).toFixed(4), (bB[k].rmse * 1e3).toFixed(4), (bB[k].rmse / bB[k].rmv).toFixed(3)])});
}

// ---------------------------------------------------------------- heat map (test days x hour)
function lerpColor(c1, c2, t) {
  const p = c => [1, 3, 5].map(k => parseInt(c.slice(k, k + 2), 16));
  const a = p(c1), b = p(c2);
  return "rgb(" + a.map((v, k) => Math.round(v + (b[k] - v) * t)).join(",") + ")";
}
function diverging(t) { // t in [-1, 1]
  const stops = ["--div0", "--div1", "--divm", "--div3", "--div4"].map(css);
  const u = (Math.max(-1, Math.min(1, t)) + 1) * 2, k = Math.min(3, Math.floor(u));
  return lerpColor(stops[k], stops[k + 1], u - k);
}
function renderHeat() {
  const metric = document.getElementById("heat-metric").value, scope = document.getElementById("heat-scope").value;
  const pos = state.bus, b = D.buses[pos];
  const buses = scope === "bus" ? [pos] : D.buses.map(x => x.pos);
  const vals = TEST_DAYS.map(di => { const row = [];
    for (let hr = 0; hr < 24; hr++) { let acc = 0, n = 0;
      for (let s = hr * 4; s < hr * 4 + 4; s++) for (const p of buses) { const r = stepRecord(di, s, p);
        acc += metric === "ratio" ? r.sB / r.sA : metric === "zA" ? (r.e / r.sA) ** 2 : (r.e / r.sB) ** 2; n++; }
      row.push(acc / n); }
    return row; });
  let L;
  if (metric === "ratio") { let mx = 0; vals.forEach(r => r.forEach(v => { mx = Math.max(mx, Math.abs(Math.log(v))); })); L = mx || 0.01; }
  else L = Math.log(4);
  const what = metric === "ratio" ? "σ_B / σ_A" : metric === "zA" ? "mean z² under A" : "mean z² under B";
  document.getElementById("heat-sub").textContent = what + ", hourly mean of 4 steps" + (scope === "bus" ? " at " + b.bus + " | " + b.name : " and all 43 buses") +
    "; log scale centred at 1" + (metric === "ratio" ? "" : ", saturating at 1/4 and 4") + ". Click a cell to select the day.";
  const lo = Math.exp(-L), hi = Math.exp(L);
  const box = document.getElementById("leg-heat"); box.textContent = "";
  const sv = el("svg", {width: 250, height: 26}, box);
  for (let k = 0; k < 44; k++) el("rect", {x: 15 + k * 5, y: 0, width: 5.5, height: 9, fill: diverging(-1 + 2 * k / 43)}, sv);
  [[15, lo], [125, 1], [235, hi]].forEach(([px, v], k) => { const t = el("text", {x: px, y: 22, "text-anchor": k === 0 ? "start" : k === 2 ? "end" : "middle"}, sv); t.textContent = v.toFixed(metric === "ratio" ? 3 : 2); });
  const plot = document.querySelector("#card-heat .plot");
  const rowH = 5, f = frame(plot, {height: TEST_DAYS.length * rowH + 44, margin: {l: 44, b: 34, t: 6}, aria: "Heat map of " + what});
  const x = linear(0, 24, f.m.l, f.m.l + f.iw), cw = f.iw / 24;
  vals.forEach((row, k) => { const di = TEST_DAYS[k], yy = f.m.t + k * rowH;
    row.forEach((v, hr) => {
      const r = el("rect", {x: x(hr), y: yy, width: cw + 0.3, height: rowH + 0.3, fill: diverging(Math.log(v) / L)}, f.svg);
      r.style.cursor = "pointer";
      r.addEventListener("mousemove", evt => showTip(evt, dayLabel(D.days[di]) + ", " + String(hr).padStart(2, "0") + ":00–" + String(hr + 1).padStart(2, "0") + ":00",
        [{k: what, v: v.toFixed(3)}]));
      r.addEventListener("mouseleave", hideTip);
      r.addEventListener("click", () => { setDay(di); });
    });
    if (di === state.day) el("rect", {x: f.m.l - 1, y: yy - 0.5, width: f.iw + 2, height: rowH + 1, fill: "none", stroke: css("--sel"), "stroke-width": 1.5}, f.svg);
    if (k % 6 === 0) { const t = el("text", {x: f.m.l - 6, y: yy + rowH, "text-anchor": "end"}, f.svg); t.textContent = String(D.days[di].day); }
  });
  xAxisNumeric(f, x, 0, 24, "hour of day", [0, 3, 6, 9, 12, 15, 18, 21, 24], v => String(v).padStart(2, "0"));
  const yl = el("text", {x: 10, y: f.m.t + f.ih / 2, transform: "rotate(-90 10 " + (f.m.t + f.ih / 2) + ")", "text-anchor": "middle"}, f.svg); yl.textContent = "test day of year";
  TABLES.heat = () => ({cols: ["day"].concat(Array.from({length: 24}, (_, k) => String(k).padStart(2, "0"))),
    rows: vals.map((row, k) => [String(D.days[TEST_DAYS[k]].day)].concat(row.map(v => v.toFixed(3))))});
}

// ---------------------------------------------------------------- aggregate: per-bus
function renderBusVariance() {
  const S = 1e8, cA = col(CFG.A), cB = col(CFG.B), cC = col(CFG.C);
  const q = (v, p) => v[Math.min(v.length - 1, Math.floor(p * (v.length - 1) + 0.5))];
  const stats = D.buses.map(b => { const v = []; for (const di of TEST_DAYS) for (let s = 0; s < SPD; s++) v.push(wB(di, s, b.pos) * S); v.sort((x, y) => x - y);
    return {b, wa: D.w_a[b.pos] * S, wc: D.w_c[b.pos] * S, q05: q(v, 0.05), q50: q(v, 0.5), q95: q(v, 0.95), min: v[0], max: v[v.length - 1]}; });
  legend("leg-bus", [{label: "A: learned w_i", color: cA, kind: "dot"}, {label: "B: median w_i(x), bar 5–95 % over test steps", color: cB, kind: "dot"}, {label: "C: refitted constant", color: cC, kind: "dot"}]);
  const plot = document.querySelector("#card-bus .plot"), f = frame(plot, {height: 280, margin: {b: 44}, aria: "Per-bus residual variance"});
  const hi = Math.max(...stats.map(s => s.q95)) * 1.06, lo = 0;
  const y = linear(lo, hi, f.m.t + f.ih, f.m.t), step = f.iw / NB, x = p => f.m.l + step * (p + 0.5);
  yAxis(f, y, lo, hi, "residual variance (10⁻⁸ p.u.²)", 5);
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: f.m.t + f.ih, y2: f.m.t + f.ih, stroke: css("--axis")}, f.svg);
  stats.forEach(st => { const b = st.b, px = x(b.pos);
    if (b.pos === state.bus) el("rect", {x: px - step / 2, y: f.m.t, width: step, height: f.ih, fill: css("--hover"), stroke: css("--sel"), "stroke-width": 1}, f.svg);
    if (b.pos % 2 === 0 || NB < 25) { const t = el("text", {x: px, y: f.m.t + f.ih + 14, "text-anchor": "middle"}, f.svg); t.textContent = String(b.bus); }
    if (b.zi) { const t = el("text", {x: px, y: f.m.t + f.ih + 26, "text-anchor": "middle"}, f.svg); t.textContent = "ZI"; }
    const ox = Math.min(4, step / 4);
    el("circle", {cx: px - ox, cy: y(st.wa), r: 3.2, fill: cA, stroke: css("--surface"), "stroke-width": 1}, f.svg);
    el("line", {x1: px, x2: px, y1: y(st.q05), y2: y(st.q95), stroke: cB, "stroke-width": 2, "stroke-linecap": "round"}, f.svg);
    el("circle", {cx: px, cy: y(st.q50), r: 3.2, fill: cB, stroke: css("--surface"), "stroke-width": 1}, f.svg);
    el("circle", {cx: px + ox, cy: y(st.wc), r: 3.2, fill: cC, stroke: css("--surface"), "stroke-width": 1}, f.svg);
    const hit = el("rect", {x: px - step / 2, y: f.m.t, width: step, height: f.ih, fill: "transparent"}, f.svg);
    hit.style.cursor = "pointer";
    hit.addEventListener("mousemove", evt => showTip(evt, busLabel(b), [{k: "A: w_i", v: st.wa.toFixed(2), color: cA},
      {k: "B: q05 / median / q95", v: st.q05.toFixed(2) + " / " + st.q50.toFixed(2) + " / " + st.q95.toFixed(2), color: cB},
      {k: "B: min / max", v: st.min.toFixed(2) + " / " + st.max.toFixed(2)}, {k: "C: w_i", v: st.wc.toFixed(2), color: cC}]));
    hit.addEventListener("mouseleave", hideTip);
    hit.addEventListener("click", () => setBus(b.pos));
  });
  const tl = el("text", {x: f.m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, f.svg); tl.textContent = "pandapower bus index (ZI = zero-injection bus); variances, not standard deviations";
  TABLES.bus = () => ({cols: ["bus", "SimBench name", "role", "w_i A", "B min", "B q05", "B median", "B q95", "B max", "w C", "B median / A"],
    rows: stats.map(st => [String(st.b.bus), st.b.name, st.b.role, st.wa.toFixed(3), st.min.toFixed(3), st.q05.toFixed(3), st.q50.toFixed(3), st.q95.toFixed(3), st.max.toFixed(3), st.wc.toFixed(3), (st.q50 / st.wa).toFixed(3)])});
}
function renderBus() {
  const metric = document.getElementById("bus-metric").value;
  if (metric === "w") { renderBusVariance(); return; }
  const scale = metric === "crps" ? 1e4 : metric === "mean_interval_width_95" ? 1e3 : 1;
  const cfgs = [CFG.A, CFG.B, CFG.C];
  const byKey = {}; D.bus_metrics.forEach(r => { byKey[r.configuration + "|" + r.bus] = r; });
  legend("leg-bus", cfgs.map(c => ({label: SHORT[c], color: col(c), kind: "dot"})).concat(metric === "coverage_95" ? [{label: "nominal 0.95", color: css("--ink2"), dash: "4 4", width: 1.2}] :
    metric === "z_rms" ? [{label: "ideal 1", color: css("--ink2"), dash: "4 4", width: 1.2}] : []));
  const plot = document.querySelector("#card-bus .plot"), f = frame(plot, {height: 280, margin: {b: 44}, aria: "Per-bus " + metric});
  const vals = []; cfgs.forEach(c => D.buses.forEach(b => vals.push(byKey[c + "|" + b.bus][metric] * scale)));
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (metric === "coverage_95") { lo = Math.min(lo, 0.95); hi = Math.max(hi, 0.95); }
  if (metric === "z_rms") { lo = Math.min(lo, 1); hi = Math.max(hi, 1); }
  const pad = (hi - lo) * 0.08 || 0.01; lo -= pad; hi += pad;
  const y = linear(lo, hi, f.m.t + f.ih, f.m.t), step = f.iw / NB, x = p => f.m.l + step * (p + 0.5);
  yAxis(f, y, lo, hi, metric === "crps" ? "CRPS (10⁻⁴ p.u.)" : metric === "mean_interval_width_95" ? "95 % width (10⁻³ p.u.)" : metric.replace("_", " "), 5);
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: f.m.t + f.ih, y2: f.m.t + f.ih, stroke: css("--axis")}, f.svg);
  if (metric === "coverage_95" || metric === "z_rms") { const ref = metric === "coverage_95" ? 0.95 : 1;
    el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(ref), y2: y(ref), stroke: css("--ink2"), "stroke-dasharray": "4 4", "stroke-width": 1.2}, f.svg); }
  D.buses.forEach(b => {
    const px = x(b.pos);
    if (b.pos === state.bus) el("rect", {x: px - step / 2, y: f.m.t, width: step, height: f.ih, fill: css("--hover"), stroke: css("--sel"), "stroke-width": 1}, f.svg);
    if (b.pos % 2 === 0 || NB < 25) { const t = el("text", {x: px, y: f.m.t + f.ih + 14, "text-anchor": "middle"}, f.svg); t.textContent = String(b.bus); }
    if (b.zi) { const t = el("text", {x: px, y: f.m.t + f.ih + 26, "text-anchor": "middle"}, f.svg); t.textContent = "ZI"; }
    cfgs.forEach((c, k) => el("circle", {cx: px + (k - 1) * Math.min(4, step / 4), cy: y(byKey[c + "|" + b.bus][metric] * scale), r: 3.4, fill: col(c), stroke: css("--surface"), "stroke-width": 1.2}, f.svg));
    const hit = el("rect", {x: px - step / 2, y: f.m.t, width: step, height: f.ih, fill: "transparent"}, f.svg);
    hit.style.cursor = "pointer";
    hit.addEventListener("mousemove", evt => showTip(evt, busLabel(b), cfgs.map(c => ({k: SHORT[c], v: fmtSig(byKey[c + "|" + b.bus][metric] * scale, 4), color: col(c)}))));
    hit.addEventListener("mouseleave", hideTip);
    hit.addEventListener("click", () => setBus(b.pos));
  });
  const tl = el("text", {x: f.m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, f.svg); tl.textContent = "pandapower bus index (ZI = zero-injection bus)";
  TABLES.bus = () => ({cols: ["bus", "SimBench name", "role"].concat(cfgs.map(c => SHORT[c])).concat(["B − A"]),
    rows: D.buses.map(b => { const v = cfgs.map(c => byKey[c + "|" + b.bus][metric] * scale);
      return [String(b.bus), b.name, b.role].concat(v.map(t => fmtSig(t, 5))).concat([fmtSig(v[1] - v[0], 3)]); })});
}

// ---------------------------------------------------------------- aggregate: daily difference
function renderDailyDots(metric, scope) {
  const cfgs = [CFG.A, CFG.B, CFG.C], scale = metric === "coverage_95" ? 100 : metric === "mean_interval_width_95" ? 1e3 : 1;
  const ref = metric === "coverage_95" ? 95 : metric === "z_rms" ? 1 : null;
  const label = metric === "coverage_95" ? "95 % coverage (%)" : metric === "mean_interval_width_95" ? "95 % width (10⁻³ p.u.)" : "z RMS";
  document.getElementById("daily-sub").textContent = label + " per test day (" + SCOPE_LABEL[scope] + "); click a day to select it";
  const get = (c, day) => D.daily.find(r => r.configuration === c && r.scope === scope && r.day_of_year === day);
  const rows = TEST_DAYS.map(di => ({di, day: D.days[di].day, v: cfgs.map(c => get(c, D.days[di].day)[metric] * scale)}));
  legend("leg-daily", cfgs.map(c => ({label: SHORT[c], color: col(c), kind: "dot"})).concat(ref !== null ? [{label: metric === "z_rms" ? "ideal 1" : "nominal 95 %", color: css("--ink2"), dash: "4 4", width: 1.2}] : []));
  const plot = document.querySelector("#card-daily .plot"), f = frame(plot, {height: 280, margin: {b: 40}, aria: "Day-wise " + label});
  const all = rows.flatMap(r => r.v).concat(ref !== null ? [ref] : []);
  let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.08 || 0.01; lo -= pad; hi += pad;
  const y = linear(lo, hi, f.m.t + f.ih, f.m.t), step = f.iw / rows.length;
  yAxis(f, y, lo, hi, label, 5);
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: f.m.t + f.ih, y2: f.m.t + f.ih, stroke: css("--axis")}, f.svg);
  if (ref !== null) el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(ref), y2: y(ref), stroke: css("--ink2"), "stroke-dasharray": "4 4", "stroke-width": 1.2}, f.svg);
  rows.forEach((r, k) => {
    const px = f.m.l + k * step;
    if (r.di === state.day) el("rect", {x: px, y: f.m.t, width: step, height: f.ih, fill: css("--hover"), stroke: css("--sel"), "stroke-width": 1}, f.svg);
    cfgs.forEach((c, j) => el("circle", {cx: px + step / 2, cy: y(r.v[j]), r: 3, fill: col(c), stroke: css("--surface"), "stroke-width": 1}, f.svg));
    const hit = el("rect", {x: px, y: f.m.t, width: step, height: f.ih, fill: "transparent"}, f.svg);
    hit.style.cursor = "pointer";
    hit.addEventListener("mousemove", evt => showTip(evt, dayLabel(D.days[r.di]), cfgs.map((c, j) => ({k: SHORT[c], v: fmtSig(r.v[j], 4), color: col(c)}))));
    hit.addEventListener("mouseleave", hideTip);
    hit.addEventListener("click", () => setDay(r.di));
    if (k % 6 === 0) { const t = el("text", {x: px + step / 2, y: f.m.t + f.ih + 14, "text-anchor": "middle"}, f.svg); t.textContent = String(r.day); }
  });
  const tl = el("text", {x: f.m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, f.svg); tl.textContent = "test day of year (chronological: Jan–Feb, then Dec)";
  TABLES.daily = () => ({cols: ["day", "date"].concat(cfgs.map(c => SHORT[c])), rows: rows.map(r => [String(r.day), D.days[r.di].date].concat(r.v.map(v => fmtSig(v, 5))))});
}
function renderDailyDiff() {
  const metric = document.getElementById("daily-metric").value, scope = document.getElementById("daily-scope").value;
  if (metric !== "nlpd" && metric !== "crps") { renderDailyDots(metric, scope); return; }
  document.getElementById("daily-sub").textContent = "daily score of B minus A (" + SCOPE_LABEL[scope] + "); negative: B better on that day; click a bar to select the day";
  const scale = metric === "crps" ? 1e6 : 1;
  const get = (c, day) => D.daily.find(r => r.configuration === c && r.scope === scope && r.day_of_year === day);
  const rows = TEST_DAYS.map(di => { const day = D.days[di].day, a = get(CFG.A, day), bb = get(CFG.B, day), cc = get(CFG.C, day);
    return {di, day, a: a[metric] * scale, b: bb[metric] * scale, c: cc[metric] * scale, d: (bb[metric] - a[metric]) * scale}; });
  const cA = col(CFG.A), cB = col(CFG.B);
  const better = rows.filter(r => r.d < 0).length;
  legend("leg-daily", [{label: "B better (" + better + " of " + rows.length + " days)", color: cB, kind: "bar"}, {label: "A better (" + (rows.length - better) + " days)", color: cA, kind: "bar"}]);
  const plot = document.querySelector("#card-daily .plot"), f = frame(plot, {height: 280, margin: {b: 40}, aria: "Daily B minus A difference"});
  let lo = Math.min(0, ...rows.map(r => r.d)), hi = Math.max(0, ...rows.map(r => r.d)); const pad = (hi - lo) * 0.08 || 0.01; lo -= pad; hi += pad;
  const y = linear(lo, hi, f.m.t + f.ih, f.m.t), step = f.iw / rows.length;
  yAxis(f, y, lo, hi, (metric === "crps" ? "Δ CRPS (10⁻⁶ p.u.)" : "Δ NLPD") + ", B − A", 5);
  rows.forEach((r, k) => {
    const px = f.m.l + k * step, w = Math.max(1, step - 2), y0 = y(0), y1 = y(r.d), top = Math.min(y0, y1), hgt = Math.max(1, Math.abs(y1 - y0));
    if (r.di === state.day) el("rect", {x: px, y: f.m.t, width: step, height: f.ih, fill: css("--hover"), stroke: css("--sel"), "stroke-width": 1}, f.svg);
    el("rect", {x: px + 1, y: top, width: w, height: hgt, rx: Math.min(2, w / 2), fill: r.d < 0 ? cB : cA}, f.svg);
    const hit = el("rect", {x: px, y: f.m.t, width: step, height: f.ih, fill: "transparent"}, f.svg);
    hit.style.cursor = "pointer";
    hit.addEventListener("mousemove", evt => showTip(evt, dayLabel(D.days[r.di]), [{k: "A", v: r.a.toFixed(4), color: cA}, {k: "B", v: r.b.toFixed(4), color: cB},
      {k: "C", v: r.c.toFixed(4), color: col(CFG.C)}, {k: "B − A", v: r.d.toFixed(4)}]));
    hit.addEventListener("mouseleave", hideTip);
    hit.addEventListener("click", () => setDay(r.di));
    if (k % 6 === 0) { const t = el("text", {x: px + step / 2, y: f.m.t + f.ih + 14, "text-anchor": "middle"}, f.svg); t.textContent = String(r.day); }
  });
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(0), y2: y(0), stroke: css("--axis")}, f.svg);
  const tl = el("text", {x: f.m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, f.svg); tl.textContent = "test day of year (chronological: Jan–Feb, then Dec)";
  TABLES.daily = () => ({cols: ["day", "date", "A", "B", "C", "B − A"], rows: rows.map(r => [String(r.day), D.days[r.di].date, r.a.toFixed(5), r.b.toFixed(5), r.c.toFixed(5), r.d.toFixed(5)])});
}

// ---------------------------------------------------------------- aggregate: conditional
const COND_LABEL = {load_level: "true total load (tercile)", pv_level: "true PV generation", reverse_power_flow: "reverse power flow at the transformer",
  voltage_level_min_vm: "true minimum |V| (tercile)", measured_v_mean_feature: "measured mean |V| feature (tercile)", time_of_day: "time of day"};
function renderCond() {
  const cond = document.getElementById("cond-condition").value, metric = document.getElementById("cond-metric").value, scope = document.getElementById("cond-scope").value;
  const scale = metric === "mean_interval_width_95" ? 1e3 : 1, cfgs = [CFG.A, CFG.B, CFG.C];
  const rows = D.conditional.filter(r => r.condition === cond && r.scope === scope);
  const bins = [...new Set(rows.map(r => r.bin))];
  const order = ["zero", "low", "medium", "high", "no", "yes", "00-06", "06-12", "12-18", "18-24"];
  bins.sort((p, q) => order.indexOf(p) - order.indexOf(q));
  const get = (c, bn) => rows.find(r => r.configuration === c && r.bin === bn);
  legend("leg-cond", cfgs.map(c => ({label: SHORT[c], color: col(c), kind: "dot"})).concat(metric === "coverage_95" ? [{label: "nominal 0.95", color: css("--ink2"), dash: "4 4", width: 1.2}] :
    metric === "z_rms" ? [{label: "ideal 1", color: css("--ink2"), dash: "4 4", width: 1.2}] : []));
  const plot = document.querySelector("#card-cond .plot"), f = frame(plot, {height: 260, margin: {b: 46}, aria: "Conditional " + metric});
  const vals = []; bins.forEach(bn => cfgs.forEach(c => { const r = get(c, bn); if (r) vals.push(r[metric] * scale); }));
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (metric === "coverage_95") { lo = Math.min(lo, 0.95); hi = Math.max(hi, 0.95); }
  if (metric === "z_rms") { lo = Math.min(lo, 1); hi = Math.max(hi, 1); }
  const pad = (hi - lo) * 0.1 || 0.01; lo -= pad; hi += pad;
  const y = linear(lo, hi, f.m.t + f.ih, f.m.t), step = f.iw / bins.length;
  yAxis(f, y, lo, hi, metric === "mean_interval_width_95" ? "95 % width (10⁻³ p.u.)" : metric.replace("_", " "), 5);
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: f.m.t + f.ih, y2: f.m.t + f.ih, stroke: css("--axis")}, f.svg);
  if (metric === "coverage_95" || metric === "z_rms") { const ref = metric === "coverage_95" ? 0.95 : 1;
    el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(ref), y2: y(ref), stroke: css("--ink2"), "stroke-dasharray": "4 4", "stroke-width": 1.2}, f.svg); }
  bins.forEach((bn, k) => {
    const cx = f.m.l + step * (k + 0.5), any = get(CFG.A, bn);
    cfgs.forEach((c, j) => { const r = get(c, bn); if (!r) return; const px = cx + (j - 1) * 14;
      el("line", {x1: px, x2: px, y1: y(lo), y2: y(r[metric] * scale), stroke: col(c), "stroke-width": 2, "stroke-opacity": 0.35}, f.svg);
      el("circle", {cx: px, cy: y(r[metric] * scale), r: 5, fill: col(c), stroke: css("--surface"), "stroke-width": 2}, f.svg); });
    const t1 = el("text", {x: cx, y: f.m.t + f.ih + 15, "text-anchor": "middle"}, f.svg); t1.textContent = bn;
    const t2 = el("text", {x: cx, y: f.m.t + f.ih + 28, "text-anchor": "middle"}, f.svg); t2.textContent = any ? any.n_timesteps + " steps, " + any.n_days + " days" : "";
    const hit = el("rect", {x: cx - step / 2, y: f.m.t, width: step, height: f.ih, fill: "transparent"}, f.svg);
    hit.addEventListener("mousemove", evt => showTip(evt, COND_LABEL[cond] + ": " + bn, cfgs.map(c => { const r = get(c, bn); return {k: SHORT[c], v: r ? fmtSig(r[metric] * scale, 4) : "–", color: col(c)}; })
      .concat(any ? [{k: "time steps / days", v: any.n_timesteps + " / " + any.n_days}] : [])));
    hit.addEventListener("mouseleave", hideTip);
  });
  const tl = el("text", {x: f.m.l + f.iw / 2, y: f.H - 3, "text-anchor": "middle"}, f.svg); tl.textContent = COND_LABEL[cond] || cond;
  TABLES.cond = () => ({cols: ["bin", "steps", "days"].concat(cfgs.map(c => SHORT[c])), rows: bins.map(bn => { const a = get(CFG.A, bn);
    return [bn, a ? String(a.n_timesteps) : "", a ? String(a.n_days) : ""].concat(cfgs.map(c => { const r = get(c, bn); return r ? fmtSig(r[metric] * scale, 5) : "–"; })); })});
}

// ---------------------------------------------------------------- aggregate: reliability
function renderRel() {
  const scope = document.getElementById("rel-scope").value, cfgs = [CFG.A, CFG.B, CFG.C];
  const series = cfgs.map(c => D.reliability.filter(r => r.configuration === c && r.scope === scope).sort((p, q) => p.nominal - q.nominal));
  legend("leg-rel", cfgs.map(c => ({label: SHORT[c], color: col(c)})));
  const plot = document.querySelector("#card-rel .plot"), f = frame(plot, {height: 260, aria: "Coverage deviation by nominal level"});
  const devs = series.flatMap(s => s.map(r => (r.observed - r.nominal) * 100));
  let lo = Math.min(0, ...devs), hi = Math.max(0, ...devs); const pad = (hi - lo) * 0.08 || 0.5; lo -= pad; hi += pad;
  const x = linear(0, 1, f.m.l, f.m.l + f.iw), y = linear(lo, hi, f.m.t + f.ih, f.m.t);
  yAxis(f, y, lo, hi, "observed − nominal (percentage points)", 5);
  xAxisNumeric(f, x, 0, 1, "nominal coverage of the central interval", [0, 0.2, 0.4, 0.6, 0.8, 1], v => v.toFixed(1));
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(0), y2: y(0), stroke: css("--axis")}, f.svg);
  series.forEach((s, k) => el("path", {d: pathD(s.map(r => x(r.nominal)), s.map(r => y((r.observed - r.nominal) * 100))), fill: "none", stroke: col(cfgs[k]), "stroke-width": 2}, f.svg));
  const nominals = series[0].map(r => r.nominal);
  const g = el("g", {visibility: "hidden", "pointer-events": "none"}, f.svg), vl = el("line", {y1: f.m.t, y2: f.m.t + f.ih, stroke: css("--ink2"), "stroke-dasharray": "3 3"}, g);
  const dots = cfgs.map(c => el("circle", {r: 3.5, fill: col(c), stroke: css("--surface"), "stroke-width": 2}, g));
  const hit = el("rect", {x: f.m.l, y: f.m.t, width: f.iw, height: f.ih, fill: "transparent"}, f.svg);
  hit.addEventListener("mousemove", evt => { const r = f.svg.getBoundingClientRect(), nx = x.inv((evt.clientX - r.left) * f.W / r.width);
    let i = 0; nominals.forEach((v, k) => { if (Math.abs(v - nx) < Math.abs(nominals[i] - nx)) i = k; });
    g.setAttribute("visibility", "visible"); vl.setAttribute("x1", x(nominals[i])); vl.setAttribute("x2", x(nominals[i]));
    series.forEach((s, k) => { dots[k].setAttribute("cx", x(s[i].nominal)); dots[k].setAttribute("cy", y((s[i].observed - s[i].nominal) * 100)); });
    showTip(evt, "nominal " + (nominals[i] * 100).toFixed(0) + " %", series.map((s, k) => ({k: SHORT[cfgs[k]], v: (s[i].observed * 100).toFixed(2) + " %  (" + ((s[i].observed - s[i].nominal) * 100 >= 0 ? "+" : "") + ((s[i].observed - s[i].nominal) * 100).toFixed(2) + ")", color: col(cfgs[k])}))); });
  hit.addEventListener("mouseleave", () => { g.setAttribute("visibility", "hidden"); hideTip(); });
  TABLES.rel = () => ({cols: ["nominal"].concat(cfgs.map(c => SHORT[c] + " observed")), rows: nominals.map((v, i) => [v.toFixed(3)].concat(series.map(s => s[i].observed.toFixed(4))))});
}

// ---------------------------------------------------------------- aggregate: standardized residuals
function renderZ() {
  const scope = document.getElementById("z-scope").value, logy = document.getElementById("z-yscale").value === "log";
  const pick = b => scope === "all_predicted_buses" || (scope === "measured" && b.measured) || (scope === "unmeasured" && !b.measured) ||
    (scope === "zero_injection" && b.zi) || (scope === "bus" && b.pos === state.bus);
  const buses = D.buses.filter(pick).map(b => b.pos);
  const W = 0.25, L = 5, nb = Math.round(2 * L / W), hA = new Float64Array(nb), hB = new Float64Array(nb);
  let n = 0, outA = 0, outB = 0, t3A = 0, t3B = 0, sA = 0, sB = 0;
  for (const di of TEST_DAYS) for (let s = 0; s < SPD; s++) for (const p of buses) {
    const r = stepRecord(di, s, p), za = r.e / r.sA, zb = r.e / r.sB; n++; sA += za * za; sB += zb * zb;
    if (Math.abs(za) > 3) t3A++; if (Math.abs(zb) > 3) t3B++;
    const ka = Math.floor((za + L) / W), kb = Math.floor((zb + L) / W);
    if (ka >= 0 && ka < nb) hA[ka]++; else outA++;
    if (kb >= 0 && kb < nb) hB[kb]++; else outB++;
  }
  const dens = h => Array.from(h, c => c / (n * W)), dA = dens(hA), dB = dens(hB);
  const centers = Array.from({length: nb}, (_, k) => -L + (k + 0.5) * W), phi = z => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  const where = scope === "bus" ? D.buses[state.bus].bus + " | " + D.buses[state.bus].name : SCOPE_LABEL[scope];
  document.getElementById("z-sub").textContent = where + ", " + n + " test predictions. |z| > 3: A " + (100 * t3A / n).toFixed(2) + " %, B " + (100 * t3B / n).toFixed(2) +
    " % (Gaussian 0.27 %). z RMS: A " + Math.sqrt(sA / n).toFixed(3) + ", B " + Math.sqrt(sB / n).toFixed(3) + ". Outside ±5: A " + outA + ", B " + outB + ".";
  const cA = col(CFG.A), cB = col(CFG.B), g = css("--ink2");
  legend("leg-z", [{label: "A homoscedastic", color: cA}, {label: "B heteroscedastic", color: cB}, {label: "standard normal", color: g, dash: "4 4", width: 1.2}]);
  const plot = document.querySelector("#card-z .plot"), f = frame(plot, {height: 260, aria: "Histogram of standardized residuals"});
  const tf = v => logy ? Math.log10(Math.max(v, 1e-5)) : v;
  const vals = dA.concat(dB).concat(centers.map(phi)).map(tf);
  const lo = logy ? -5 : 0, hi = Math.max(...vals) + (logy ? 0.2 : 0.03);
  const x = linear(-L, L, f.m.l, f.m.l + f.iw), y = linear(lo, hi, f.m.t + f.ih, f.m.t);
  if (logy) { const {svg, m, iw} = f; for (let e = -5; e <= Math.floor(hi); e++) { const py = y(e);
      el("line", {x1: m.l, x2: m.l + iw, y1: py, y2: py, stroke: css("--grid")}, svg); const t = el("text", {x: m.l - 6, y: py + 3.5, "text-anchor": "end"}, svg); t.textContent = "1e" + e; }
    const tl = el("text", {x: 12, y: f.m.t + f.ih / 2, transform: "rotate(-90 12 " + (f.m.t + f.ih / 2) + ")", "text-anchor": "middle"}, svg); tl.textContent = "density (log)"; }
  else yAxis(f, y, lo, hi, "density", 5);
  xAxisNumeric(f, x, -L, L, "standardized residual z", [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], v => String(v));
  const stepPath = d => { let p = ""; d.forEach((v, k) => { const x0 = x(-L + k * W), x1 = x(-L + (k + 1) * W), yy = y(tf(v)); p += (k ? "L" : "M") + x0.toFixed(1) + "," + yy.toFixed(1) + "L" + x1.toFixed(1) + "," + yy.toFixed(1); }); return p; };
  const zs = Array.from({length: 201}, (_, k) => -L + k * 2 * L / 200);
  el("path", {d: pathD(zs.map(x), zs.map(z => y(tf(phi(z))))), fill: "none", stroke: g, "stroke-width": 1.2, "stroke-dasharray": "4 4"}, f.svg);
  el("path", {d: stepPath(dA), fill: "none", stroke: cA, "stroke-width": 2, "stroke-linejoin": "round"}, f.svg);
  el("path", {d: stepPath(dB), fill: "none", stroke: cB, "stroke-width": 2, "stroke-linejoin": "round"}, f.svg);
  const hit = el("rect", {x: f.m.l, y: f.m.t, width: f.iw, height: f.ih, fill: "transparent"}, f.svg);
  hit.addEventListener("mousemove", evt => { const r = f.svg.getBoundingClientRect(), z = x.inv((evt.clientX - r.left) * f.W / r.width), k = Math.max(0, Math.min(nb - 1, Math.floor((z + L) / W)));
    showTip(evt, "z in [" + (-L + k * W).toFixed(2) + ", " + (-L + (k + 1) * W).toFixed(2) + ")", [{k: "A density", v: dA[k].toFixed(4), color: cA}, {k: "B density", v: dB[k].toFixed(4), color: cB}, {k: "N(0, 1)", v: phi(centers[k]).toFixed(4)}]); });
  hit.addEventListener("mouseleave", hideTip);
  TABLES.z = () => ({cols: ["bin centre", "density A", "density B", "N(0,1)"], rows: centers.map((c, k) => [c.toFixed(3), dA[k].toFixed(5), dB[k].toFixed(5), phi(c).toFixed(5)])});
}

// ---------------------------------------------------------------- aggregate: multiplier
function renderMult() {
  const pos = state.bus, b = D.buses[pos], fname = D.meta.curve_feature;
  const pts = [];
  D.days.forEach((d, di) => { for (let s = 0; s < SPD; s++) pts.push({x: FEAT[di * SPD + s], m: wB(di, s, pos) / D.w_a[pos], test: d.dataset === "test", di, s}); });
  document.getElementById("mult-sub").textContent = "w_i(x) / w_i against the feature '" + fname + "' (mean of the measured |V|, p.u.)" +
    (WB_SHARED ? "; the multiplier is shared by all buses" : " at " + b.bus + " | " + b.name) + ". Shaded: range of the 5 variance-model days; outside it the feature is clipped, so the multiplier is flat.";
  const ink = css("--ink"), grey = css("--ink2"), cB = col(CFG.B);
  const tp = pts.filter(p => p.test), cr = D.meta.clip_range;
  if (cr) { const below = tp.filter(p => p.x < cr[0]).length / tp.length, above = tp.filter(p => p.x > cr[1]).length / tp.length;
    document.getElementById("mult-sub").textContent += " Test steps outside the range: " + (100 * below).toFixed(1) + " % below, " + (100 * above).toFixed(1) + " % above."; }
  legend("leg-mult", [{label: "test-day steps", color: cB, kind: "dot"}, {label: "variance-model-day steps (fit data)", color: ink, kind: "ring"},
    {label: "multiplier 1 (= A)", color: grey, dash: "4 4", width: 1.2}]);
  const plot = document.querySelector("#card-mult .plot"), f = frame(plot, {height: 260, aria: "Variance multiplier against feature"});
  let x0 = Math.min(...pts.map(p => p.x)), x1 = Math.max(...pts.map(p => p.x)), m0 = Math.min(1, ...pts.map(p => p.m)), m1 = Math.max(1, ...pts.map(p => p.m));
  const px = (x1 - x0) * 0.04, pm = (m1 - m0) * 0.08 || 0.05; x0 -= px; x1 += px; m0 = Math.max(0, m0 - pm); m1 += pm;
  const x = linear(x0, x1, f.m.l, f.m.l + f.iw), y = linear(m0, m1, f.m.t + f.ih, f.m.t);
  if (D.meta.clip_range) el("rect", {x: x(D.meta.clip_range[0]), y: f.m.t, width: x(D.meta.clip_range[1]) - x(D.meta.clip_range[0]), height: f.ih, fill: css("--hover")}, f.svg);
  yAxis(f, y, m0, m1, "multiplier w_i(x) / w_i", 5);
  const tx = niceTicks(x0, x1, 6); xAxisNumeric(f, x, x0, x1, "feature " + fname + " (p.u.)", tx.ticks, v => v.toFixed(decimals(tx.step)));
  el("line", {x1: f.m.l, x2: f.m.l + f.iw, y1: y(1), y2: y(1), stroke: grey, "stroke-dasharray": "4 4", "stroke-width": 1.2}, f.svg);
  const gt = el("g", {}, f.svg), gc = el("g", {}, f.svg);
  pts.forEach(p => { if (p.test) el("circle", {cx: x(p.x), cy: y(p.m), r: 2, fill: cB, "fill-opacity": 0.25}, gt);
    else el("circle", {cx: x(p.x), cy: y(p.m), r: 3, fill: "none", stroke: ink, "stroke-width": 1.2}, gc); });
  const hit = el("rect", {x: f.m.l, y: f.m.t, width: f.iw, height: f.ih, fill: "transparent"}, f.svg);
  hit.addEventListener("mousemove", evt => { const r = f.svg.getBoundingClientRect(), sx = (evt.clientX - r.left) * f.W / r.width, sy = (evt.clientY - r.top) * f.H / r.height;
    let best = null, bd = 144; for (const p of pts) { const d2 = (x(p.x) - sx) ** 2 + (y(p.m) - sy) ** 2; if (d2 < bd) { bd = d2; best = p; } }
    if (!best) { hideTip(); return; }
    showTip(evt, dayLabel(D.days[best.di]) + " " + hhmm(best.s / 4) + (best.test ? " (test)" : " (variance-model day)"), [{k: fname, v: best.x.toFixed(5)}, {k: "multiplier", v: best.m.toFixed(4)}]); });
  hit.addEventListener("mouseleave", hideTip);
  TABLES.mult = () => { const qs = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]; const groups = [["test days", pts.filter(p => p.test)], ["variance-model days", pts.filter(p => !p.test)]];
    return {cols: ["steps", "n"].concat(qs.map(q => "multiplier q" + Math.round(q * 100))), rows: groups.map(([name, g]) => { const v = g.map(p => p.m).sort((a, c) => a - c);
      return [name, String(v.length)].concat(qs.map(q => v[Math.min(v.length - 1, Math.floor(q * (v.length - 1) + 0.5))].toFixed(4))); })}; };
}

// ---------------------------------------------------------------- summary
function renderSummary() {
  const scope = document.getElementById("sum-scope").value, cfgs = [CFG.A0, CFG.A, CFG.B, CFG.C];
  const rows = cfgs.map(c => D.pooled.find(r => r.configuration === c && r.scope === scope));
  const cols = [["MAE (10⁻⁴)", "mae", 1e4, 3, "min"], ["RMSE (10⁻⁴)", "rmse", 1e4, 3, "min"], ["NLPD", "nlpd", 1, 4, "min"], ["CRPS (10⁻⁴)", "crps", 1e4, 4, "min"],
    ["cov 50", "coverage_50", 100, 1, 0.5], ["cov 90", "coverage_90", 100, 1, 0.9], ["cov 95", "coverage_95", 100, 2, 0.95], ["width 95 (10⁻³)", "mean_interval_width_95", 1e3, 4, "none"], ["z RMS", "z_rms", 1, 3, 1]];
  const t = document.getElementById("sum-table"); t.textContent = "";
  const hr = h("tr", null, h("thead", null, t)); h("th", "configuration", hr); cols.forEach(c => h("th", c[0], hr));
  const tb = h("tbody", null, t);
  rows.forEach((r, i) => { const tr = h("tr", null, tb); const name = h("td", null, tr); const sw = h("span", null, name, "sw");
    sw.style.cssText = "display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:6px;background:" + col(cfgs[i]); name.appendChild(document.createTextNode(SHORT[cfgs[i]]));
    cols.forEach(([, key, sc, dd, goal]) => { const td = h("td", r ? (r[key] * sc).toFixed(dd) : "–", tr);
      if (!r || goal === "none") return; const vals = rows.map(q => q ? q[key] : NaN);
      const score = v => goal === "min" ? v : Math.abs(v - goal); const best = Math.min(...vals.map(score));
      if (Math.abs(score(r[key]) - best) < 1e-12) td.classList.add("best"); }); });
  document.getElementById("sum-sub").textContent = D.meta.n_test_days + " test days × 96 steps; scope: " + SCOPE_LABEL[scope];
  const kv = document.getElementById("paired"); kv.textContent = "";
  const ph = h("tr", null, h("thead", null, kv)); ["difference", "mean", "95 % CI", "lower on"].forEach(c => h("th", c, ph));
  const pb = h("tbody", null, kv);
  const pairs = [["B_heteroscedastic", "A_homoscedastic", "B − A"], ["C_constant_refit", "A_homoscedastic", "C − A"], ["B_heteroscedastic", "C_constant_refit", "B − C"], ["A_homoscedastic", "A0_homoscedastic_original_inputs", "A − A0 (ZI inputs)"]];
  pairs.forEach(([a, bcfg, label]) => ["nlpd", "crps"].forEach(score => {
    const r = D.paired.find(q => q.configuration_a === a && q.configuration_b === bcfg && q.scope === scope && q.score === score); if (!r) return;
    const sc = score === "crps" ? 1e6 : 1, row = h("tr", null, pb);
    h("td", label + ", Δ" + score.toUpperCase() + (score === "crps" ? " (10⁻⁶)" : ""), row);
    h("td", (r.mean_day_difference_a_minus_b * sc).toFixed(4), row);
    h("td", "[" + (r.bootstrap_ci_low * sc).toFixed(4) + ", " + (r.bootstrap_ci_high * sc).toFixed(4) + "]", row);
    h("td", r.days_a_lower + " / " + r.n_days + " days", row); }));
  document.getElementById("spec-note").textContent = "B: " + D.meta.spec_b + ". C: " + D.meta.spec_c + ". Frozen before any test day was scored (hash " + D.meta.spec_hash + "); variance-model days " + D.meta.variance_model_days.join(", ") + ".";
}

// ---------------------------------------------------------------- selection plumbing
const busSel = document.getElementById("bus-select"), daySel = document.getElementById("day-select");
D.buses.forEach(b => { const o = h("option", busLabel(b), busSel); o.value = String(b.pos); });
const groups = {test: h("optgroup", null, daySel), variance_model: h("optgroup", null, daySel)};
groups.test.label = "Test days (" + D.meta.n_test_days + ")"; groups.variance_model.label = "Variance-model days (5; B and C fitted here, in-sample)";
D.days.forEach((d, i) => { const o = h("option", dayLabel(d) + (d.reverse_steps > 0 ? " · reverse flow" : ""), groups[d.dataset]); o.value = String(i); });
function fillScopes(id, scopes) { const s = document.getElementById(id); scopes.forEach(sc => { const o = h("option", SCOPE_LABEL[sc], s); o.value = sc; }); }
fillScopes("sum-scope", ["all_predicted_buses", "measured", "unmeasured", "zero_injection", "zero_injection_measured", "zero_injection_unmeasured"]);
fillScopes("daily-scope", ["all_predicted_buses", "measured", "unmeasured", "zero_injection"]);
fillScopes("rel-scope", ["all_predicted_buses", "measured", "unmeasured", "zero_injection"]);
const condSel = document.getElementById("cond-condition");
[...new Set(D.conditional.map(r => r.condition))].forEach(c => { const o = h("option", COND_LABEL[c] || c, condSel); o.value = c; });
const DAY_ORDER = TEST_DAYS.concat(D.days.map((d, i) => d.dataset !== "test" ? i : -1).filter(i => i >= 0));
function updateDayInfo() {
  const d = D.days[state.day], b = D.buses[state.bus];
  document.getElementById("dayinfo").textContent = busLabel(b) + "  ·  " + dayLabel(d) + ", " + (d.dataset === "test" ? "independent test day" : "variance-model day (B, C in-sample)") +
    "  ·  true mean load " + (d.mean_load_mw * 1e3).toFixed(1) + " kW, max PV " + (d.max_pv_mw * 1e3).toFixed(1) + " kW, reverse-flow steps " + d.reverse_steps + ", min |V| " + d.min_vm_pu.toFixed(4) + " p.u.";
}
function setBus(p) { state.bus = p; busSel.value = String(p); renderSelectionViews(); }
function setDay(i) { state.day = i; daySel.value = String(i); renderSelectionViews(); }
function renderSelectionViews() { updateDayInfo(); renderDaily(); renderEU(); renderHeat(); renderBus(); renderDailyDiff(); renderMult();
  if (document.getElementById("z-scope").value === "bus") renderZ(); refreshTables(); }
function renderAll() { renderSummary(); renderSelectionViews(); renderCond(); renderRel(); renderZ(); refreshTables(); }
busSel.addEventListener("change", () => setBus(Number(busSel.value)));
daySel.addEventListener("change", () => setDay(Number(daySel.value)));
document.getElementById("day-prev").addEventListener("click", () => { const k = DAY_ORDER.indexOf(state.day); setDay(DAY_ORDER[(k - 1 + DAY_ORDER.length) % DAY_ORDER.length]); });
document.getElementById("day-next").addEventListener("click", () => { const k = DAY_ORDER.indexOf(state.day); setDay(DAY_ORDER[(k + 1) % DAY_ORDER.length]); });
document.getElementById("show-c").addEventListener("change", e => { state.showC = e.target.checked; renderDaily(); refreshTables(); });
document.getElementById("sum-scope").addEventListener("change", renderSummary);
["heat-metric", "heat-scope"].forEach(id => document.getElementById(id).addEventListener("change", () => { renderHeat(); refreshTables(); }));
document.getElementById("bus-metric").addEventListener("change", () => { renderBus(); refreshTables(); });
["daily-metric", "daily-scope"].forEach(id => document.getElementById(id).addEventListener("change", () => { renderDailyDiff(); refreshTables(); }));
["cond-condition", "cond-metric", "cond-scope"].forEach(id => document.getElementById(id).addEventListener("change", () => { renderCond(); refreshTables(); }));
document.getElementById("rel-scope").addEventListener("change", () => { renderRel(); refreshTables(); });
["z-scope", "z-yscale"].forEach(id => document.getElementById(id).addEventListener("change", () => { renderZ(); refreshTables(); }));
document.querySelectorAll("[data-theme-set]").forEach(btn => btn.addEventListener("click", () => {
  const v = btn.dataset.themeSet;
  if (v === "auto") document.documentElement.removeAttribute("data-theme"); else document.documentElement.setAttribute("data-theme", v);
  document.querySelectorAll("[data-theme-set]").forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
  renderAll();
}));
if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
let rt = null; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderAll, 150); });
busSel.value = String(state.bus); daySel.value = String(state.day);
renderAll();
</script>
</body>
</html>
"""
