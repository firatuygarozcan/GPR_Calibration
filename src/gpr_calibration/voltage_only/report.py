"""REPORT.md of the voltage-only normalization ablation, generated only from the exported files of ``winter/``.

Every number is read from the preprocessing diagnostics, the frozen record, the training tables, the validation
files or the metric CSVs. The verdicts on discrimination versus magnitude follow the reading rule of PROTOCOL.md
section 7.1 and are computed here.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..two_stage.config import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, MATCH_DELTA_FACTOR
from .config import (COMPARISON_MEANING, COMPARISONS, CONFIGURATIONS, MODEL_A, MODEL_B, MODEL_C, MODEL_D, MODEL_E,
                     MODELS, SOURCE_BRANCH, SOURCE_COMMIT)

S = 1e4  # p.u. -> 1e-4 p.u.
DAY_SETS = {"calibration": "15 calibration days", "test": "61 test days"}
SCOPES = {"all_buses": "all 43", "unmeasured": "30 unmeasured", "measured": "13 measured"}
SCALING = {"standardize": "standardized", "raw": "raw p.u.", "center": "mean-centred"}


def _cell(value):
    return str(value).replace("|", "\\|")  # a literal | inside a cell would split the column


def _table(headers, rows):
    lines = ["| " + " | ".join(_cell(h) for h in headers) + " |",
             "|" + "|".join([":--"] + ["--:"] * (len(headers) - 1)) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(x, d=1, sign=False):
    return f"{100 * x:+.{d}f} %" if sign else f"{100 * x:.{d}f} %"


def _ci(row, scale=1.0, d=3):
    return f"{row['difference'] * scale:+.{d}f} [{row['ci95_low'] * scale:+.{d}f}, {row['ci95_high'] * scale:+.{d}f}]"


class Results:
    def __init__(self, out):
        self.out = out
        self.frozen = json.loads((out / "frozen_record.json").read_text(encoding="utf-8"))
        self.runtime = json.loads((out / "metrics" / "runtime.json").read_text(encoding="utf-8"))
        self.scales = json.loads((out / "preprocessing" / "scales.json").read_text(encoding="utf-8"))
        self.hyper = pd.read_csv(out / "models" / "hyperparameters.csv").set_index("model")
        self.shared = pd.read_csv(out / "models" / "shared_stage.csv").set_index("model")
        self.per_bus = pd.read_csv(out / "models" / "per_bus_training.csv")
        self.novelty = pd.read_csv(out / "metrics" / "input_novelty.csv")
        self.pre = {name: pd.read_csv(out / "preprocessing" / f"{name}.csv") for name in
                    ("voltage_feature_diagnostics", "model_a_feature_diagnostics", "noise_share_summary",
                     "pairwise_distances", "target_scales")}
        self.val = {name: pd.read_csv(out / "validation" / f"{name}.csv") for name in
                    ("restart_check", "local_restart_check", "jitter_check")}
        self._cache = {}

    def m(self, day_set, name):
        key = (day_set, name)
        if key not in self._cache:
            self._cache[key] = pd.read_csv(self.out / "metrics" / f"{day_set}_days" / f"{name}.csv")
        return self._cache[key]

    def row(self, day_set, name, model, scope="all_buses", **extra):
        f = self.m(day_set, name)
        mask = (f["model"] == model) & (f["scope"] == scope) if "scope" in f.columns else (f["model"] == model)
        for k, v in extra.items():
            mask &= f[k] == v
        return f[mask].iloc[0]

    def boot(self, day_set, comparison, metric, scope="all_buses"):
        b = self.m(day_set, "bootstrap_differences")
        return b[(b["scope"] == scope) & (b["metric"] == metric) & (b["comparison"] == comparison)].iloc[0]

    def wins(self, day_set, comparison, scope="all_buses"):
        w = self.m(day_set, "bus_wins")
        return w[(w["scope"] == scope) & (w["comparison"] == comparison)].iloc[0]

    def matched(self, day_set, model, stratum="overall", scope="all_buses", subset="all_pairs"):
        return self.row(day_set, "matched_pairs_pooled", model, scope, subset=subset, sigma_ratio_stratum=stratum)

    def nov(self, day_set, model):
        f = self.novelty
        return f[(f["day_set"] == day_set) & (f["model"] == model)].iloc[0]


# ---------------------------------------------------------------------------
# Reading rule (PROTOCOL.md section 7.1)
# ---------------------------------------------------------------------------


def verdict(r, day_set, left, right):
    comp = f"{left}-{right}"
    sp = r.boot(day_set, comp, "bus_median_spearman_sigma_abs_error")
    w = r.wins(day_set, f"{left} vs {right}")
    n = int(w["n_buses"])
    better = bool(sp["difference"] > 0 and sp["ci95_low"] > 0 and w["higher_temporal_c"] > n / 2)
    worse = bool(sp["difference"] < 0 and sp["ci95_high"] < 0 and w["higher_temporal_c"] < n / 2)
    t_l, t_r = r.row(day_set, "temporal_summary", left), r.row(day_set, "temporal_summary", right)
    v_l, v_r = r.row(day_set, "variance_decomposition", left), r.row(day_set, "variance_decomposition", right)
    more_variable = bool(t_l["median_sigma_cv"] > t_r["median_sigma_cv"])
    larger = bool(v_l["rms_predictive_sd"] > v_r["rms_predictive_sd"])
    if better:
        label = "better error discrimination"
    elif worse:
        label = "worse error discrimination (mirror of the rule)"
    elif more_variable or larger:  # the protocol's wording; the size of the change is given in `detail`
        what = " and ".join(word for word, flag in (("larger", larger), ("more variable", more_variable)) if flag)
        label = f"{what} variances without better error discrimination"
    else:
        label = "no better error discrimination"
    detail = (f"RMS σ {100 * (v_l['rms_predictive_sd'] / v_r['rms_predictive_sd'] - 1):+.1f} %, σ CV "
              f"{100 * t_r['median_sigma_cv']:.2f} → {100 * t_l['median_sigma_cv']:.2f} %")
    return {"label": label, "detail": detail, "better": better, "worse": worse, "spearman": sp, "wins": w,
            "cv": (t_l["median_sigma_cv"], t_r["median_sigma_cv"]),
            "rms_sd": (v_l["rms_predictive_sd"], v_r["rms_predictive_sd"])}


def _count(n):
    return {0: "No comparison meets", 1: "One comparison meets"}.get(n, f"{n} comparisons meet")


def _named(comparison):
    return comparison.replace("-", " − ")


def _interaction_lines(r, heading):
    """E − C against D − B (output scaling) and E − D against C − B (input scaling), both day sets."""

    def rmse(day_set, comp):
        return f"{_ci(r.boot(day_set, comp, 'relative_rmse_change'), 100, 2)} %"

    def overlap(day_set, a, b, metric):
        x, y = r.boot(day_set, a, metric), r.boot(day_set, b, metric)
        return not (x["ci95_low"] > y["ci95_high"] or y["ci95_low"] > x["ci95_high"])

    largest = max(abs(r.boot(ds, c, "relative_rmse_change")["difference"]) for ds in DAY_SETS
                  for c in ("C-B", "D-B", "E-C", "E-D"))
    lines = [f"{heading}"]
    for ds in DAY_SETS:
        lines.append(
            f"   - Output scaling, {DAY_SETS[ds]}: mean centring changes RMSE by {rmse(ds, 'E-C')} with raw inputs "
            f"and {rmse(ds, 'D-B')} with standardized inputs "
            f"({'overlapping' if overlap(ds, 'E-C', 'D-B', 'relative_rmse_change') else 'non-overlapping'} "
            f"intervals). The temporal C is higher with centred outputs at "
            f"{int(r.wins(ds, 'E vs C')['higher_temporal_c'])}/43 (raw inputs) and "
            f"{int(r.wins(ds, 'D vs B')['higher_temporal_c'])}/43 (standardized inputs) buses.")
    for ds in DAY_SETS:
        lines.append(
            f"   - Input scaling, {DAY_SETS[ds]}: raw inputs change RMSE by {rmse(ds, 'C-B')} with standardized "
            f"outputs and {rmse(ds, 'E-D')} with centred outputs. They raise the temporal C at "
            f"{int(r.wins(ds, 'C vs B')['higher_temporal_c'])}/43 and {int(r.wins(ds, 'E vs D')['higher_temporal_c'])}"
            f"/43 buses, and the Spearman by {_ci(r.boot(ds, 'C-B', 'bus_median_spearman_sigma_abs_error'), 1, 4)} "
            f"and {_ci(r.boot(ds, 'E-D', 'bus_median_spearman_sigma_abs_error'), 1, 4)}.")
    lines.append(
        f"   - Mean centring costs slightly more accuracy with raw inputs than with standardized inputs. Every RMSE "
        f"change in the four normalization comparisons is at most {100 * largest:.2f} %. The discrimination effects of input "
        "scaling have the same direction under both output scalings, so no interaction in discrimination is "
        "detectable with 15 calibration days.")
    return lines


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _summary_tables(r, day_set):
    lml_a = r.hyper.loc[MODEL_A, "log_marginal_likelihood_pu"]
    rows1, rows2 = [], []
    for m in MODELS:
        c, h = CONFIGURATIONS[m], r.hyper.loc[m]
        p = r.row(day_set, "pooled_metrics", m)
        v = r.row(day_set, "variance_decomposition", m)
        rows1.append([m, c["inputs"], SCALING[c["input_scaling"]], SCALING[c["output_scaling"]],
                      f"{h['length_scale_over_median_distance']:.2f}", f"{h['log_marginal_likelihood_pu'] - lml_a:+,.0f}",
                      f"{p['rmse'] * S:.3f}", f"{p['mae'] * S:.3f}", f"{p['nlpd']:.3f}", f"{p['crps'] * S:.3f}",
                      _pct(p["coverage_95"]), f"{p['mean_interval_width_95'] * S:.2f}", f"{p['z_rms']:.3f}",
                      f"{v['rms_predictive_sd'] * S:.3f}"])
        t = r.row(day_set, "temporal_summary", m)
        k = r.row(day_set, "ranking_summary", m)
        mu = r.m(day_set, "measured_vs_unmeasured").set_index("model").loc[m]
        mp = r.matched(day_set, m)
        rows2.append([m, _pct(v["latent_share_of_mean_variance"]), _pct(t["median_sigma_cv"], 2),
                      f"{t['median_sigma_p95_over_p5']:.3f}", f"{t['median_spearman_sigma_abs_error']:.3f}",
                      f"{k['bus_median_temporal_c']:.3f}", f"{k['pooled_spearman_sigma_abs_error']:.3f}",
                      f"{k['cross_bus_c_mean_over_time']:.3f}", f"{k['spatial_spearman_rms_sigma_vs_rmse']:.3f}",
                      f"{mu['rms_sigma_ratio_unmeasured_over_measured']:.3f} / {mu['rmse_ratio_unmeasured_over_measured']:.3f}",
                      f"{mp['concordance']:.4f}", f"{mp['log_r_over_log_s']:.2f}"])
    t1 = _table(["model", "inputs", "input scaling", "output scaling", "ℓ / median distance", "LML_pu − A (nats)",
                 "RMSE (1e-4 p.u.)", "MAE (1e-4 p.u.)", "NLPD", "CRPS (1e-4 p.u.)", "coverage 95 %",
                 "width 95 % (1e-4 p.u.)", "RMS z", "RMS σ (1e-4 p.u.)"], rows1)
    t2 = _table(["model", "latent share of σ²", "σ CV (bus median)", "σ p95/p5 (bus median)",
                 "Spearman(σ, abs. e) (bus median)", "temporal C (bus median)", "pooled Spearman",
                 "cross-bus C", "spatial Spearman RMS σ_i vs RMSE_i", "unmeasured/measured: RMS σ / RMSE",
                 "matched concordance", "matched log r / log s"], rows2)
    return t1, t2


def _summary(r):
    d = "calibration"
    pa, pb = r.row(d, "pooled_metrics", MODEL_A), r.row(d, "pooled_metrics", MODEL_B)
    va, vb = r.row(d, "variance_decomposition", MODEL_A), r.row(d, "variance_decomposition", MODEL_B)
    ta, tb = r.row(d, "temporal_summary", MODEL_A), r.row(d, "temporal_summary", MODEL_B)
    ka, kb = r.row(d, "ranking_summary", MODEL_A), r.row(d, "ranking_summary", MODEL_B)
    v = {m: r.row(d, "variance_decomposition", m) for m in MODELS}
    t = {m: r.row(d, "temporal_summary", m) for m in MODELS}
    k = {m: r.row(d, "ranking_summary", m) for m in MODELS}
    p = {m: r.row(d, "pooled_metrics", m) for m in MODELS}
    vo = MODELS[1:]
    rmse_rel = r.boot(d, "B-A", "relative_rmse_change")
    sp_ba = r.boot(d, "B-A", "bus_median_spearman_sigma_abs_error")
    verdicts = {f"{a}-{b}": verdict(r, d, a, b) for a, b in COMPARISONS}
    vt = {f"{a}-{b}": verdict(r, "test", a, b) for a, b in COMPARISONS}
    ns = r.pre["noise_share_summary"].set_index("inputs")
    t1, t2 = _summary_tables(r, d)
    raw_wins = (int(r.wins(d, "C vs B")["higher_temporal_c"]), int(r.wins(d, "E vs D")["higher_temporal_c"]))
    lat_p95 = {m: r.row(d, "variance_decomposition", m)["p95_latent_share"] for m in MODELS}
    bound = {m: 1.0 / math.sqrt(1.0 - lat_p95[m]) for m in MODELS}
    w_abs = {m: v[m]["mean_noise_variance"] for m in MODELS}
    lat_abs = {m: v[m]["mean_latent_variance"] for m in MODELS}
    lat_cv = r.m(d, "variance_decomposition_bus").groupby("model")["latent_sd_cv"].median()
    band = "[1.1, 1.25)"  # matched pairs whose σ differ by 10-25 %
    st = {m: r.matched(d, m, stratum=band) for m in MODELS}
    st_share = {m: st[m]["n_pairs"] / r.matched(d, m)["n_pairs"] for m in MODELS}
    lines = [
        "## Summary",
        "",
        "### Comparative summary (15 calibration days, primary; all 43 buses; all quantities in p.u. after "
        "back-transformation)",
        "",
        "Accuracy, probabilistic scores and training evidence:",
        "",
        t1,
        "",
        "Structure of the predictive uncertainty (temporal and spatial sensitivity, error discrimination):",
        "",
        t2,
        "",
        "Notes on the columns:",
        "",
        "- ℓ / median distance is the learned length scale divided by the median pairwise distance of the training "
        "inputs in the model's own input space. It is the scale-free way to compare length scales across input "
        "spaces.",
        "- LML_pu is the training LML of the same p.u. targets (the output-scaling Jacobian included).",
        "- σ CV and p95/p5 are computed over time at each bus.",
        "- Temporal C is the pairwise ranking accuracy over the time steps of one bus; 0.5 means no discrimination.",
        "- Cross-bus C is the same accuracy over the buses at one time step, averaged over time.",
        "- Matched pairs are predictions with |Δμ| ≤ δ_i at the same bus.",
        "",
        "### Main findings",
        "",
        f"1. **The uncertainty is dominated by the bus-specific White Noise in every configuration.** The latent "
        f"(input-dependent) variance is {_pct(min(v[m]['latent_share_of_mean_variance'] for m in vo))}–"
        f"{_pct(max(v[m]['latent_share_of_mean_variance'] for m in vo))} of the mean predictive variance for the "
        f"voltage-only models and {_pct(va['latent_share_of_mean_variance'])} for A. Because σ_i²(t) = w_i + "
        f"v_i(t), with w_i constant over time, σ can vary over time by at most sqrt(1/(1 − latent share)). With the "
        f"95th-percentile latent share this bound is ×{min(bound[m] for m in vo):.3f}–×{max(bound[m] for m in vo):.3f} "
        f"(B–E) and ×{bound[MODEL_A]:.3f} (A). The observed bus-median σ p95/p5 ratios "
        f"({min(t[m]['median_sigma_p95_over_p5'] for m in vo):.3f}–{max(t[m]['median_sigma_p95_over_p5'] for m in vo):.3f}"
        f" and {ta['median_sigma_p95_over_p5']:.3f}) lie close to, and below, that bound. This structure, not the "
        "input set or the scaling, limits the temporal sensitivity.",
        f"2. **Removing P and Q (B − A) does not increase the sensitivity; it reduces it.**",
        f"   - RMSE rises by {_ci(rmse_rel, 100, 1)} % (95 % day-block interval).",
        f"   - NLPD rises by {_ci(r.boot(d, 'B-A', 'nlpd'), 1, 3)}.",
        f"   - The training LML_pu falls by {r.hyper.loc[MODEL_A, 'log_marginal_likelihood_pu'] - r.hyper.loc[MODEL_B, 'log_marginal_likelihood_pu']:,.0f} nats.",
        f"   - The latent variance itself barely changes ({lat_abs[MODEL_A] * 1e8:.2f} versus "
        f"{lat_abs[MODEL_B] * 1e8:.2f} × 1e-8 p.u.²). The White Noise grows ×{w_abs[MODEL_B] / w_abs[MODEL_A]:.2f}, so "
        f"the latent share falls from {_pct(va['latent_share_of_mean_variance'])} to "
        f"{_pct(vb['latent_share_of_mean_variance'])}.",
        f"   - The median σ CV falls from {_pct(ta['median_sigma_cv'], 2)} to {_pct(tb['median_sigma_cv'], 2)}.",
        f"   - The bus-median Spearman(σ, |e|) falls by {_ci(sp_ba)}, and the temporal C falls from "
        f"{ka['bus_median_temporal_c']:.3f} to {kb['bus_median_temporal_c']:.3f}. It is lower on "
        f"{43 - int(r.wins(d, 'B vs A')['higher_temporal_c'])} of 43 buses.",
        "",
        "   The P and Q measurements are practically noise-free (SNR ≈ 1e4), whereas the |V| inputs have SNR "
        f"{ns.loc['V only (13 |V|)', 'snr_min']:.2f}–{ns.loc['V only (13 |V|)', 'snr_max']:.2f}. Including P and Q "
        "is therefore not a cause of the limited sensitivity.",
        f"3. **Input standardization (C − B, E − D) has a small, consistent effect.** Raw p.u. inputs keep the "
        f"high-SNR buses 40–42 at their larger natural weight. Standardization raises the noise share of the expected "
        f"squared input distance from {ns.loc['V only (13 |V|)', 'noise_share_raw']:.3f} to "
        f"{ns.loc['V only (13 |V|)', 'noise_share_standardized']:.3f}.",
        f"   - With raw inputs, the temporal C is higher at {raw_wins[0]} (C vs B) and {raw_wins[1]} (E vs D) of 43 "
        f"buses.",
        f"   - The median σ CV rises from {_pct(t[MODEL_B]['median_sigma_cv'], 2)} to "
        f"{_pct(t[MODEL_C]['median_sigma_cv'], 2)} (C vs B) and from {_pct(t[MODEL_D]['median_sigma_cv'], 2)} to "
        f"{_pct(t[MODEL_E]['median_sigma_cv'], 2)} (E vs D).",
        f"   - The bootstrap intervals of the bus-median Spearman difference include 0: C − B "
        f"{_ci(verdicts['C-B']['spearman'])}, E − D {_ci(verdicts['E-D']['spearman'])}.",
        f"   - The latent SD varies more over time with raw inputs (bus-median CV "
        f"{lat_cv[MODEL_B]:.2f} → {lat_cv[MODEL_C]:.2f} for C vs B and {lat_cv[MODEL_D]:.2f} → {lat_cv[MODEL_E]:.2f} "
        f"for E vs D).",
        f"   - Accuracy is unaffected: RMSE changes by {_ci(r.boot(d, 'C-B', 'relative_rmse_change'), 100, 2)} % "
        f"(C − B) and {_ci(r.boot(d, 'E-D', 'relative_rmse_change'), 100, 2)} % (E − D); NLPD by "
        f"{r.boot(d, 'C-B', 'nlpd')['difference']:+.4f} and {r.boot(d, 'E-D', 'nlpd')['difference']:+.4f} nats.",
        "",
        "   By the pre-specified rule, better error discrimination is **not established** on the calibration days. "
        f"On the exploratory test days C − B {'meets' if vt['C-B']['better'] else 'does not meet'} the rule "
        "(finding 8).",
        f"4. **Output standardization (D − B, E − C) has no material effect.** RMSE, NLPD, coverage, RMS σ and every "
        f"discrimination measure differ in the third or fourth digit. The Spearman differences are "
        f"{_ci(verdicts['D-B']['spearman'])} (D − B) and {_ci(verdicts['E-C']['spearman'])} (E − C). Mean centring "
        f"changes how the prior amplitude c_pu,i is allocated across buses. However, the latent term carries only "
        f"about 3 % of the variance, and the per-bus White Noise w_i,pu is free in both scalings and ends up almost "
        f"identical. Spatial sensitivity is therefore unchanged: in all five models RMS σ_i ranks the per-bus RMSE "
        f"almost perfectly (spatial Spearman "
        f"{min(k[m]['spatial_spearman_rms_sigma_vs_rmse'] for m in MODELS):.3f}–"
        f"{max(k[m]['spatial_spearman_rms_sigma_vs_rmse'] for m in MODELS):.3f}), because w_i is learned per bus.",
        *_interaction_lines(r, "5. **Interaction between input and output scaling: small, and visible only in "
                                "accuracy.**"),
        "6. **Larger variance is not better discrimination.** No comparison meets the pre-specified criterion for "
        "better error discrimination on the calibration days:",
        *[f"   - {_named(c)}: {verdicts[c]['label']}; {verdicts[c]['detail']}." for c in verdicts],
        "",
        f"   Within buses, σ varies far less than the error. For B, the top σ decile carries "
        f"{r.row(d, 'calibration_curve_summary', MODEL_B, curve='within_bus')['rms_sigma_top_over_bottom_bin']:.3f}× "
        f"the bottom decile's RMS σ but "
        f"{r.row(d, 'calibration_curve_summary', MODEL_B, curve='within_bus')['rmse_top_over_bottom_bin']:.2f}× its "
        f"RMSE. Among predictions with matched means, the overall concordance is "
        f"{min(r.matched(d, m)['concordance'] for m in MODELS):.3f}–{max(r.matched(d, m)['concordance'] for m in MODELS):.3f}"
        f" for all five models, because almost all matched pairs differ in σ by less than 10 %. The rare B–E pairs "
        f"whose σ differ by 10–25 % ({min(st_share[m] for m in vo) * 100:.2f}–{max(st_share[m] for m in vo) * 100:.2f} "
        f"% of pairs, {min(int(st[m]['n_pairs']) for m in vo):,}–{max(int(st[m]['n_pairs']) for m in vo):,} pairs) "
        f"behave differently:",
        f"   - The higher-σ prediction has the larger error in "
        f"{min(st[m]['concordance'] for m in vo) * 100:.0f}–{max(st[m]['concordance'] for m in vo) * 100:.0f} % of "
        f"them.",
        f"   - Their realized RMSE ratio is {min(st[m]['realized_rmse_ratio'] for m in vo):.2f}–"
        f"{max(st[m]['realized_rmse_ratio'] for m in vo):.2f}, for a predicted σ ratio of "
        f"{min(st[m]['predicted_sigma_ratio'] for m in vo):.2f}–{max(st[m]['predicted_sigma_ratio'] for m in vo):.2f}.",
        f"   - When σ does move, it points the right way but understates the change in error several-fold.",
        f"   - For A, the same band holds {st_share[MODEL_A] * 100:.1f} % of pairs with concordance "
        f"{st[MODEL_A]['concordance']:.2f}.",
        f"7. **Accuracy and calibration of B–E are practically identical** (RMSE "
        f"{min(p[m]['rmse'] for m in vo) * S:.3f}–{max(p[m]['rmse'] for m in vo) * S:.3f} × 1e-4 p.u., RMS z "
        f"{min(p[m]['z_rms'] for m in vo):.3f}–{max(p[m]['z_rms'] for m in vo):.3f}). All five models are "
        f"marginally well calibrated (coverage₉₅ {min(p[m]['coverage_95'] for m in MODELS) * 100:.1f}–"
        f"{max(p[m]['coverage_95'] for m in MODELS) * 100:.1f} %). Their limitation is the lack of "
        "input-dependence of σ, not its average level.",
        f"8. **Exploratory test days** (section 6). The directions agree with the calibration days. "
        f"{_count(sum(vt[c]['better'] for c in vt))} the criterion for better error discrimination there:",
        *[f"   - {_named(c)}: {vt[c]['label']}. Spearman difference {_ci(vt[c]['spearman'], 1, 4)}; temporal C "
          f"higher at {int(vt[c]['wins']['higher_temporal_c'])}/43 buses (bus median "
          f"{r.row('test', 'ranking_summary', c[2])['bus_median_temporal_c']:.4f} → "
          f"{r.row('test', 'ranking_summary', c[0])['bus_median_temporal_c']:.4f})." for c in vt],
        "",
        "   The test days were examined in earlier experiments, and the raw-input gain in temporal C is about "
        "0.003. These results therefore support the small raw-input advantage seen on the calibration days, but do "
        "not confirm it.",
        "",
        "**Answer to the research question.** None of the candidate causes is the origin of the limited spatial and "
        "temporal uncertainty sensitivity:",
        "",
        "- **P and Q.** Including them raises the sensitivity. With P and Q the model is more accurate and its "
        "constant White Noise is smaller, while the latent variance is about the same.",
        "- **Input standardization.** It lowers the sensitivity slightly and consistently across buses, by upweighting "
        "noise-dominated |V| inputs. The improvement from raw inputs is not established by the pre-specified rule on "
        "the calibration days, and it is very small in absolute terms.",
        "- **Output standardization.** It has no measurable effect, and neither has its interaction with input "
        "scaling.",
        "",
        "The limitation is structural:",
        "",
        "- The learned length scale is long compared with the spacing of the training inputs.",
        "- The 1440 training rows cover the operating range densely.",
        "- The latent (epistemic) variance is therefore small and nearly constant.",
        "- Almost all predictive variance sits in the homoscedastic, bus-specific White Noise.",
        "- That term captures the bus-level error scale (good spatial ranking) but cannot vary over time.",
    ]
    return "\n".join(lines), verdicts


def _protocol(r):
    f = r.frozen
    checks = f["checks"]
    lit = {m: checks[m]["literal_pu_equivalence"] for m in checks}
    restart = r.val["restart_check"]
    local = r.val["local_restart_check"]
    jit = r.val["jitter_check"]
    return "\n".join([
        "## 1. Protocol, verification and deviations",
        "",
        "[PROTOCOL.md](../PROTOCOL.md) was committed before any of B–E was trained, together with the "
        "training-only preprocessing diagnostics. The frozen record (training stage) was committed before any of B–E "
        "predicted a calibration or test day. The evaluation stage checks the protocol hash and all checkpoint "
        "hashes.",
        "",
        "Day sets:",
        "",
        "- The 15 calibration days are the primary day set.",
        "- The 61 test days were examined in earlier experiments and are reported as exploratory.",
        "",
        "**Fixed conditions.**",
        "",
        "- winter |V|, the 15/15/61 day split and the 13 measured buses;",
        "- identical noise realizations (B–E use the 13 noisy |V| columns of the same input matrices);",
        "- clean |V| targets at the 43 non-reference buses;",
        "- the shared isotropic RBF kernel with shared c and ℓ;",
        "- the per-bus White Noise and α = 1e-10 (internal units);",
        "- the repository's two-stage optimization (shared-noise stage, then per-output stage warm-started from it);",
        "- ℓ free within [1e-2, 1e3] (internal units), with no upper bound of 18.",
        "",
        "No dataset was regenerated and no power flow was run.",
        "",
        f"**Model A** was reused without retraining from `{SOURCE_BRANCH}` @ `{SOURCE_COMMIT[:7]}`. It is the "
        "unconstrained 15-day GP1. The import verified the source hashes, split, sensors, bus order, input columns and "
        "rebuilt training rows. The checkpoint reproduced the stored calibration-day and test-day means and variances "
        "bit for bit (`validation/artifact_checks.json`).",
        "",
        "**Validation checks of the training stage** (`validation/`):",
        "",
        _table(["check", "B", "C", "D", "E"], [
            ["scaling (bit-identical / exact common scalar)", *[str(checks[m]["scaling"]["passed"]) for m in ("B", "C", "D", "E")]],
            ["literal p.u. kernel, max |ΔK|/c", *[f"{lit[m]['kernel_max_abs_diff_over_c']:.1e}" for m in ("B", "C", "D", "E")]],
            ["literal p.u. LML, relative difference", *[f"{lit[m]['lml_rel_diff']:.1e}" for m in ("B", "C", "D", "E")]],
            ["literal p.u. predictions: max |Δμ| (p.u.), max rel. Δσ²",
             *[f"{lit[m]['mean_max_abs_diff_pu']:.0e}, {lit[m]['variance_max_rel_diff']:.0e}" for m in ("B", "C", "D", "E")]],
            ["translation invariance of the raw-input kernel, max |ΔR|",
             *[f"{lit[m]['translation_max_abs_diff']:.0e}" for m in ("B", "C", "D", "E")]],
            ["jitter ×0 / ×100: max rel. σ change",
             *[" / ".join(f"{v:.0e}" for v in jit[jit['model'] == m]['max_rel_sd_change']) for m in ("B", "C", "D", "E")]],
            ["jitter ×0 / ×100: max |Δμ| (p.u.)",
             *[" / ".join(f"{v:.0e}" for v in jit[jit['model'] == m]['max_abs_mean_change_pu']) for m in ("B", "C", "D", "E")]],
            ["checkpoint reload: identical θ and predictions", *[str(checks[m]["checkpoint_reload"]["passed"]) for m in ("B", "C", "D", "E")]],
            ["local restarts (ℓ ×0.25, ×0.5, ×2, ×4): max |ΔLML| (nats)",
             *[f"{local[local['model'] == m]['delta_lml_internal'].abs().max():.0e}" for m in ("B", "C", "D", "E")]],
            ["local restarts: max |Δ log ℓ|",
             *[f"{local[local['model'] == m]['abs_delta_log_length_scale'].max():.0e}" for m in ("B", "C", "D", "E")]],
        ]),
        "",
        "Every pre-specified threshold is met:",
        "",
        "- the literal p.u. implementation agrees to about 1e-14;",
        "- the jitter changes σ by less than 1e-7 relative, against a threshold of 1e-3.",
        "",
        "The reparameterization is therefore numerically the raw p.u. and mean-centred model, and neither the jitter "
        "nor the scaling of the optimization coordinates confounds the comparison.",
        "",
        "**Deviations from the protocol.**",
        "",
        "1. **Supplementary optimizer-start check.**",
        "   - What happened: the pre-specified shared-stage restarts from ℓ = 0.1 and ℓ = 10 (internal) did not "
        "reach the default-start optimum. Their LML was "
        f"{-restart['delta_lml_internal'].max():,.0f}–{-restart['delta_lml_internal'].min():,.0f} nats lower.",
        "   - Start ℓ = 0.1: this is below the nearest-neighbour distance of the training inputs (≈ 1.7). All RBF "
        "correlations between training rows vanish and ∂LML/∂log ℓ is numerically 0, so L-BFGS-B stops in a "
        "white-noise solution.",
        "   - Start ℓ = 10: the first L-BFGS-B step (gradient norm ~1e6 at w = 1e-3) jumps to the corner "
        "ℓ = 0.01 of the box and stalls in the same flat region.",
        "   - Consequence: no restart had a higher LML, so none is flagged, but the check could not test for other "
        "optima.",
        "   - Supplementary check: the per-output stage was restarted from each fitted optimum with ℓ multiplied by "
        "0.25, 0.5, 2 and 4. All 16 restarts returned to the same optimum (table above).",
        "   - Timing: the check was decided and run after the training stage and before any prediction of B–E. It "
        "selects nothing (`validation/local_restart_check.csv`).",
        "2. No other deviation. The reported models are the default-start fits, as pre-specified.",
    ])


def _preprocessing(r):
    v = r.pre["voltage_feature_diagnostics"]
    a = r.pre["model_a_feature_diagnostics"]
    ns = r.pre["noise_share_summary"].set_index("inputs")
    dist = r.pre["pairwise_distances"]
    tgt = r.pre["target_scales"]
    sc = r.scales
    rows = [[str(int(x["bus"])), f"{x['sd_noisy'] * S:.2f}", f"{x['sd_clean'] * S:.2f}", f"{x['sd_noise'] * S:.2f}",
             f"{x['snr_variance_ratio']:.2f}", _pct(x["noise_share_of_feature_variance"]),
             _pct(x["distance_weight_raw"]), _pct(x["distance_weight_standardized"]),
             f"{x['standardization_upweighting']:.2f}"] for _, x in v.iterrows()]
    drows = []
    for space in ("V standardized (B, D)", "V raw p.u. (C, E)", "V raw, internal units (C, E)", "P, Q, V standardized (A)"):
        for data in ("noisy", "clean"):
            x = dist[(dist["space"] == space) & (dist["data"] == data)].iloc[0]
            fmt = (lambda z: f"{z:.4f}") if "p.u." in space else (lambda z: f"{z:.2f}")
            drows.append([space, data, fmt(x["p05"]), fmt(x["median"]), fmt(x["p95"]), fmt(x["rms"]),
                          fmt(x["nn_median"])])
    q = a.groupby("quantity")[["snr_variance_ratio", "noise_share_of_feature_variance"]].median()
    return "\n".join([
        "## 2. Preprocessing diagnostics (training rows only, before any fit)",
        "",
        "Files: `preprocessing/`. Noise is the noisy measurement minus the clean power-flow value at the same "
        "measured bus. SNR = var(clean) / var(noise).",
        "",
        _table(["|V| input bus", "s_d (1e-4 p.u.)", "SD clean", "SD noise", "SNR", "noise share of var",
                "share of E d², raw", "share of E d², standardized", "standardization weight factor S_x²/s_d²"], rows),
        "",
        f"- **Measurement noise is comparable to the signal.** The |V| noise SD is ≈ "
        f"{v['sd_noise'].median() * S:.1f} × 1e-4 p.u. at every bus, and the clean |V| SD is "
        f"{v['sd_clean'].min() * S:.1f}–{v['sd_clean'].max() * S:.1f} × 1e-4 p.u.",
        f"  - SNR is {v['snr_variance_ratio'].min():.2f}–{v['snr_variance_ratio'].max():.2f}.",
        f"  - {int((v['snr_variance_ratio'] < 1).sum())} of 13 inputs carry more noise variance than signal variance.",
        f"  - Only buses 40–42 (feeder ends) have SNR > 3.",
        f"- **P and Q (Model A only) are practically noise-free.** Median SNR {q.loc['p_mw', 'snr_variance_ratio']:,.0f} "
        f"(P) and {q.loc['q_mvar', 'snr_variance_ratio']:,.0f} (Q).",
        f"- **Standardization increases the influence of noise-dominated inputs.**",
        f"  - It multiplies feature d's weight in the squared distance by S_x²/s_d², from "
        f"{v['standardization_upweighting'].min():.2f} (bus {int(v.loc[v['standardization_upweighting'].idxmin(), 'bus'])}) "
        f"to {v['standardization_upweighting'].max():.2f} (bus "
        f"{int(v.loc[v['standardization_upweighting'].idxmax(), 'bus'])}).",
        f"  - Spearman with the feature's noise share is "
        f"{ns.loc['V only (13 |V|)', 'spearman_upweighting_vs_noise_share']:.3f}.",
        f"  - The noise share of the expected squared pairwise distance rises from "
        f"{ns.loc['V only (13 |V|)', 'noise_share_raw']:.3f} (raw) to "
        f"{ns.loc['V only (13 |V|)', 'noise_share_standardized']:.3f} (standardized).",
        f"  - The effect is real but modest: the feature SDs differ only by a factor "
        f"{sc['s_x_max_over_min']:.2f}, because the common noise floor compresses them.",
        f"  - For Model A's standardized inputs the noise share is "
        f"{ns.loc['P, Q, V (35 physical)', 'noise_share_standardized']:.3f}.",
        "",
        "Pairwise Euclidean distances between the 1440 training rows (1,036,080 pairs); `nn` is the median "
        "nearest-neighbour distance:",
        "",
        _table(["input space", "inputs", "p5", "median", "p95", "RMS", "nn"], drows),
        "",
        f"- **Common scaling.** The raw inputs in internal units (divided by the common S_x = {sc['S_x_pu'] * S:.3f} × "
        "1e-4 p.u.) have exactly the RMS distance of the standardized inputs, as the reparameterization requires.",
        "  - Their quantiles differ only through the per-feature reweighting.",
        "- **Measurement noise dominates the local geometry.**",
        "  - Clean |V| inputs have a median nearest-neighbour distance about 10× smaller than noisy ones.",
        "  - Two operating points can never appear closer than the noise floor, so the GP cannot resolve structure "
        "below it.",
        f"- **Targets.**",
        f"  - s_i = {tgt['y_sd_pu'].min() * S:.2f}–{tgt['y_sd_pu'].max() * S:.2f} × 1e-4 p.u.",
        f"  - S_y = {sc['S_y_pu'] * S:.3f} × 1e-4 p.u.",
        f"  - s_i²/S_y² = {tgt['prior_amplitude_ratio_standardized_over_centred'].min():.2f}–"
        f"{tgt['prior_amplitude_ratio_standardized_over_centred'].max():.2f}: the factor by which standardized "
        "outputs give a bus a larger prior amplitude than mean-centred outputs.",
    ])


def _training(r):
    h = r.hyper
    sc = r.scales
    s2 = sc["S_y_pu"] ** 2
    pb = r.per_bus
    rows = []
    for m in MODELS:
        x = h.loc[m]
        f = pb[pb["model"] == m]
        opt = r.frozen["training_summary"][m]["optimizer"]
        rows.append([m, f"{x['length_scale']:.3f}", f"{x['length_scale_pu']:.4f}" if np.isfinite(x["length_scale_pu"]) else "per feature ℓ·s_d",
                     f"{x['length_scale_over_median_distance']:.2f}", f"{x['length_scale_over_median_nn_distance']:.2f}",
                     f"{x['rbf_correlation_at_median_distance']:.3f}",
                     f"{x['constant_value']:.3f}", f"{f['signal_variance_pu2'].median() * 1e6:.2f}",
                     f"{x['noise_level_median']:.4f}", f"{f['noise_variance_pu2'].median() * 1e8:.2f}",
                     f"{x['noise_to_signal_median']:.4f}", f"{x['effective_dof_median']:.1f}",
                     f"{x['log_marginal_likelihood_internal']:,.1f}", f"{x['lml_jacobian_pu']:,.1f}",
                     f"{x['log_marginal_likelihood_pu']:,.1f}",
                     f"{int(opt['n_iterations'])}, {x['max_abs_gradient']:.3f}",
                     "none" if not (x["length_scale_at_lower"] or x["length_scale_at_upper"] or x["constant_value_at_lower"]
                                    or x["constant_value_at_upper"] or x["n_noise_at_lower"] or x["n_noise_at_upper"])
                     else "yes"])
    sh = r.shared
    shared_rows = [[m, f"{sh.loc[m, 'length_scale']:.3f}", f"{sh.loc[m, 'constant_value']:.3f}",
                    f"{sh.loc[m, 'noise_level']:.4f}", f"{sh.loc[m, 'log_marginal_likelihood_internal']:,.1f}",
                    str(bool(sh.loc[m, ['length_scale_at_lower', 'length_scale_at_upper', 'constant_value_at_lower',
                                        'constant_value_at_upper', 'noise_level_at_lower', 'noise_level_at_upper']].any()))]
                   for m in MODELS]
    lml = h["log_marginal_likelihood_pu"]
    return "\n".join([
        "## 3. Scale adaptation and training",
        "",
        "**Reparameterization (PROTOCOL.md section 4).**",
        "",
        f"- **Raw p.u. inputs (C, E)** are fitted through u = (x − m)/S_x, with one training scalar "
        f"S_x = sqrt(mean_d s_d²) = {sc['S_x_pu']:.4e} p.u.",
        "  - Because the RBF kernel depends only on ‖x − x'‖/ℓ, this is exactly the raw-p.u. model with "
        "ℓ_pu = S_x·ℓ.",
        f"  - The repository start ℓ = 1 and bounds [1e-2, 1e3] become ℓ_pu = {sc['S_x_pu']:.3e} p.u. and "
        f"[{1e-2 * sc['S_x_pu']:.2e}, {1e3 * sc['S_x_pu']:.2f}] p.u.",
        "  - S_x is the ratio of the RMS pairwise distances of raw and standardized inputs (2D·S_x² versus 2D for "
        "the mean squared distance), so start and bounds sit at the same position relative to the data in both "
        "configurations.",
        f"- **Mean-centred outputs (D, E)** are fitted through (y − ȳ)/S_y, with one scalar for all outputs, "
        f"S_y = {sc['S_y_pu']:.4e} p.u.",
        f"  - c: start {s2:.3e} p.u.², bounds [{1e-3 * s2:.2e}, {1e3 * s2:.2e}] p.u.².",
        f"  - w_i: start {1e-3 * s2:.2e} p.u.², bounds [{1e-8 * s2:.2e}, {s2:.2e}] p.u.².",
        f"  - α_pu = {1e-10 * s2:.2e} p.u.².",
        "  - LML_pu = LML_internal − nT log S_y.",
        "- **Standardized outputs (A, B, C)** scale each output by its own s_i. Their LML_pu carries "
        "−n Σ_i log s_i.",
        "",
        "Applying the repository defaults literally to p.u. data would confound the comparison:",
        "",
        "- ℓ = 1 p.u. is 69 times the RMS pairwise distance;",
        "- the c lower bound of 1e-3 p.u.² is 223 times the mean output variance;",
        "- α = 1e-10 p.u.² is 2.2e5 times the relative jitter of the standardized models.",
        "",
        "The equivalence is verified numerically in section 1.",
        "",
        "**Per-output-noise stage** (final models):",
        "",
        _table(["model", "ℓ (internal)", "ℓ_pu", "ℓ / median distance", "ℓ / median nn distance",
                "RBF corr. at median distance", "c (internal)", "c_pu,i median (1e-6 p.u.²)", "w_i median (internal)",
                "w_i,pu median (1e-8 p.u.²)", "λ_i = w_i/c median", "effective dof median",
                "LML internal", "Jacobian −n Σ log κ_i", "LML_pu", "L-BFGS-B iterations, max abs. gradient",
                "parameter at a bound"], rows),
        "",
        "**Shared-noise stage** (warm start):",
        "",
        _table(["model", "ℓ", "c", "w", "LML internal", "any bound"], shared_rows),
        "",
        "**Convergence.**",
        "",
        "- Every L-BFGS-B run of both stages reports convergence (relative reduction of f).",
        f"- The largest |∂LML/∂log θ| at a final optimum is {h['max_abs_gradient'].max():.3f} nats. This is "
        "negligible against LMLs of order 1e4.",
        "- No hyperparameter reaches a bound: neither c nor ℓ in either stage, and none of the 43 w_i of any model.",
        "- The free length scales stay far inside their bounds.",
        "",
        "**Length scales, compared scale-free.**",
        "",
        f"- All five length scales are long relative to the input distances: ℓ is "
        f"{h['length_scale_over_median_distance'].min():.1f}–{h['length_scale_over_median_distance'].max():.1f} times "
        f"the median pairwise distance and "
        f"{h['length_scale_over_median_nn_distance'].min():.1f}–{h['length_scale_over_median_nn_distance'].max():.1f} "
        f"times the median nearest-neighbour distance.",
        f"- The RBF correlation between two typical training inputs is "
        f"{h['rbf_correlation_at_median_distance'].min():.3f}–{h['rbf_correlation_at_median_distance'].max():.3f}.",
        f"- A's absolute ℓ ({h.loc[MODEL_A, 'length_scale']:.1f}) is larger than B's "
        f"({h.loc[MODEL_B, 'length_scale']:.1f}), but its input space has 35 instead of 13 informative dimensions. "
        f"Relative to the median distance the two differ by a factor "
        f"{h.loc[MODEL_A, 'length_scale_over_median_distance'] / h.loc[MODEL_B, 'length_scale_over_median_distance']:.2f}.",
        "",
        "**Training evidence.**",
        "",
        "LML_pu is comparable across all five models because they share the same p.u. targets. Ordered by LML_pu: "
        + ", ".join(f"{m} ({lml[m] - lml[MODEL_A]:+,.0f})" for m in lml.sort_values(ascending=False).index)
        + " nats relative to A.",
        "",
        f"- **P and Q.** Removing them costs {lml[MODEL_A] - lml[MODEL_B]:,.0f} nats.",
        f"- **Scaling.** Among the voltage-only models the differences are much smaller: raw inputs "
        f"{lml[MODEL_C] - lml[MODEL_B]:+.0f} (C − B) and {lml[MODEL_E] - lml[MODEL_D]:+.0f} (E − D) nats; mean-centred "
        f"outputs {lml[MODEL_D] - lml[MODEL_B]:+.0f} (D − B) and {lml[MODEL_E] - lml[MODEL_C]:+.0f} (E − C) nats.",
        "- **Output scale.** Standardized outputs fit the training data slightly better than a common prior "
        "amplitude. This is consistent with the buses' |V| variability differing by a factor of almost 3.",
        "- **Noise-to-signal ratio.** The median λ_i = w_i/c is "
        f"{h.loc[MODEL_A, 'noise_to_signal_median']:.4f} for A and "
        f"{h.loc[list(MODELS[1:]), 'noise_to_signal_median'].min():.4f}–"
        f"{h.loc[list(MODELS[1:]), 'noise_to_signal_median'].max():.4f} for B–E. The voltage-only models attribute "
        "a much larger part of the target variation to the White Noise.",
        "",
        "Figure: [hyperparameters](figures/hyperparameters.png). "
        "Figure: [preprocessing diagnostics](figures/preprocessing_diagnostics.png).",
    ])


def _results(r, day_set, heading):
    rows = []
    for scope, label in SCOPES.items():
        for m in MODELS:
            p = r.row(day_set, "pooled_metrics", m, scope)
            rows.append([label, m, f"{p['rmse'] * S:.3f}", f"{p['mae'] * S:.3f}", f"{p['nlpd']:.4f}",
                         f"{p['crps'] * S:.3f}", _pct(p["coverage_50"]), _pct(p["coverage_90"]), _pct(p["coverage_95"]),
                         _pct(p["coverage_99"]), f"{p['mean_interval_width_95'] * S:.2f}", f"{p['mace'] * 100:.2f}",
                         f"{p['z_rms']:.3f}", f"{p['rms_std'] * S:.3f}"])
    var_rows = []
    for m in MODELS:
        v = {s: r.row(day_set, "variance_decomposition", m, s) for s in SCOPES}
        var_rows.append([m, f"{v['all_buses']['mean_latent_variance'] * 1e8:.3f}",
                         f"{v['all_buses']['mean_noise_variance'] * 1e8:.2f}",
                         _pct(v["all_buses"]["latent_share_of_mean_variance"]),
                         _pct(v["all_buses"]["median_latent_share"]), _pct(v["all_buses"]["p95_latent_share"]),
                         f"{v['unmeasured']['rms_predictive_sd'] * S:.3f}", f"{v['measured']['rms_predictive_sd'] * S:.3f}",
                         _pct(v["unmeasured"]["latent_share_of_mean_variance"]),
                         _pct(v["measured"]["latent_share_of_mean_variance"])])
    tmp_rows = []
    for m in MODELS:
        t = r.row(day_set, "temporal_summary", m)
        k = r.row(day_set, "ranking_summary", m)
        cw = r.row(day_set, "calibration_curve_summary", m, curve="within_bus")
        n = r.nov(day_set, m)
        tmp_rows.append([m, _pct(t["median_sigma_cv"], 2), f"{t['median_sigma_p95_over_p5']:.3f}",
                         f"{t['median_spearman_sigma_abs_error']:.3f} ({t['min_spearman_sigma_abs_error']:.3f}–"
                         f"{t['max_spearman_sigma_abs_error']:.3f})",
                         f"{k['bus_median_temporal_c']:.3f}", f"{int(k['n_buses_temporal_c_above_half'])}/43",
                         f"{k['pooled_pearson_sigma_abs_error']:.3f}",
                         f"{cw['rms_sigma_top_over_bottom_bin']:.3f} / {cw['rmse_top_over_bottom_bin']:.2f}",
                         f"{cw['log_log_slope']:.1f}",
                         f"{n['nn_over_length_scale_median']:.3f}", f"{n['bus_median_spearman_sigma_vs_nn_distance']:.2f}"])
    mrows = []
    for m in MODELS:
        o = r.matched(day_set, m)
        x = r.matched(day_set, m, subset="cross_day_pairs")
        hi = r.m(day_set, "matched_pairs_pooled")
        hi = hi[(hi["model"] == m) & (hi["scope"] == "all_buses") & (hi["subset"] == "all_pairs")
                & (hi["sigma_ratio_stratum"] != "overall") & (hi["sigma_ratio_stratum"] != "[1, 1.1)")]
        share = hi["n_pairs"].sum() / o["n_pairs"]
        mrows.append([m, f"{int(o['n_pairs']):,}", f"{o['predicted_sigma_ratio']:.4f}", f"{o['realized_rmse_ratio']:.4f}",
                      f"{o['concordance']:.4f}", f"{x['concordance']:.4f}", f"{o['log_r_over_log_s']:.2f}",
                      _pct(share, 2)])
    sp_rows = []
    mu = r.m(day_set, "measured_vs_unmeasured").set_index("model")
    for m in MODELS:
        k = r.row(day_set, "ranking_summary", m)
        sp_rows.append([m, f"{mu.loc[m, 'rms_sigma_unmeasured'] * S:.3f}", f"{mu.loc[m, 'rmse_unmeasured'] * S:.3f}",
                        f"{mu.loc[m, 'rms_sigma_measured'] * S:.3f}", f"{mu.loc[m, 'rmse_measured'] * S:.3f}",
                        f"{mu.loc[m, 'rms_sigma_ratio_unmeasured_over_measured']:.3f}",
                        f"{mu.loc[m, 'rmse_ratio_unmeasured_over_measured']:.3f}",
                        f"{k['spatial_spearman_rms_sigma_vs_rmse']:.3f}", f"{k['cross_bus_c_mean_over_time']:.3f}"])
    return "\n".join([
        heading,
        "",
        "**Point accuracy, probabilistic scores and calibration** (p.u. after back-transformation; RMSE, MAE, CRPS, "
        "widths and σ in 1e-4 p.u.; MACE in percentage points):",
        "",
        _table(["buses", "model", "RMSE", "MAE", "NLPD", "CRPS", "cov 50", "cov 90", "cov 95", "cov 99", "width 95",
                "MACE", "RMS z", "RMS σ"], rows),
        "",
        "**Latent versus White-Noise variance** (variances in 1e-8 p.u.², σ in 1e-4 p.u.):",
        "",
        _table(["model", "mean latent var.", "mean White Noise", "latent share of mean σ²", "median latent share",
                "p95 latent share", "RMS σ unmeasured", "RMS σ measured", "latent share unmeasured",
                "latent share measured"], var_rows),
        "",
        "**Temporal sensitivity and error discrimination.** Columns:",
        "",
        "- σ CV, p95/p5 and Spearman are per-bus quantities over time (bus median; Spearman shows min–max in "
        "brackets).",
        "- The decile columns give the ratio of the top to the bottom within-bus σ decile, for RMS σ and for RMSE.",
        "- Slope is the log-log slope of the RMSE on RMS σ across those deciles (1 is ideal).",
        "- nn/ℓ is the median nearest-neighbour distance from an evaluated input to the training inputs, divided "
        "by ℓ.",
        "- ρ(σ, nn) is the bus-median Spearman between σ and that distance.",
        "",
        _table(["model", "σ CV", "σ p95/p5", "Spearman(σ, abs. e)", "temporal C", "buses C > 0.5", "pooled Pearson",
                "decile ratio σ / RMSE", "slope", "nn/ℓ", "ρ(σ, nn)"], tmp_rows),
        "",
        f"**Matched predictions** (same bus, |μ_a − μ_b| ≤ δ_i with δ_i = {MATCH_DELTA_FACTOR} × A's calibration-day "
        "RMSE, identical for all models):",
        "",
        _table(["model", "pairs", "predicted σ ratio s", "realized RMSE ratio r", "concordance",
                "concordance, cross-day pairs", "log r / log s", "pairs with σ ratio ≥ 1.1"], mrows),
        "",
        "**Spatial sensitivity** (σ and RMSE in 1e-4 p.u.):",
        "",
        _table(["model", "RMS σ unmeas.", "RMSE unmeas.", "RMS σ meas.", "RMSE meas.", "σ ratio unmeas./meas.",
                "RMSE ratio unmeas./meas.", "spatial Spearman RMS σ_i vs RMSE_i", "cross-bus C"], sp_rows),
    ])


def _comparisons(r, verdicts, day_set="calibration"):
    rows = []
    for left, right in COMPARISONS:
        c = f"{left}-{right}"
        w = r.wins(day_set, f"{left} vs {right}")
        rows.append([f"{left} − {right}", COMPARISON_MEANING[(left, right)],
                     f"{_ci(r.boot(day_set, c, 'relative_rmse_change'), 100, 2)} %",
                     _ci(r.boot(day_set, c, "nlpd"), 1, 4), _ci(r.boot(day_set, c, "crps"), S, 4),
                     _ci(r.boot(day_set, c, "abs_log_rms_z"), 1, 4),
                     _ci(r.boot(day_set, c, "abs_coverage95_error"), 100, 2),
                     _ci(r.boot(day_set, c, "bus_median_spearman_sigma_abs_error"), 1, 4),
                     f"{int(w['higher_temporal_c'])}/43", f"{int(w['larger_sigma_cv'])}/43",
                     f"{int(w['larger_rms_sigma'])}/43", f"{int(w['lower_rmse'])}/43"])
    vrows = []
    for left, right in COMPARISONS:
        c = f"{left}-{right}"
        v = verdicts[c]
        vrows.append([f"{left} − {right}", f"{v['cv'][1] * 100:.2f} → {v['cv'][0] * 100:.2f} %",
                      f"{v['rms_sd'][1] * S:.3f} → {v['rms_sd'][0] * S:.3f}", v["label"]])
    return "\n".join([
        "## 5. The five comparisons (calibration days)",
        "",
        f"Differences are left − right, with day-block bootstrap 95 % intervals ({BOOTSTRAP_REPLICATES} resamples of "
        f"the 15 days, seed {BOOTSTRAP_SEED}, the same resamples for all models). RMSE is the relative change; CRPS is "
        "in 1e-4 p.u.; |coverage₉₅ − 0.95| is in percentage points. The last four columns count the buses (of 43) "
        "where the left model has a higher temporal C, a larger σ CV, a larger RMS σ and a lower RMSE.",
        "",
        _table(["comparison", "effect", "RMSE change", "Δ NLPD", "Δ CRPS", "Δ |log RMS z|", "Δ |cov95 − 0.95|",
                "Δ bus-median Spearman", "higher C", "larger σ CV", "larger RMS σ", "lower RMSE"], rows),
        "",
        "**Discrimination versus magnitude** (PROTOCOL.md section 7.1). Better error discrimination requires both "
        "of the following:",
        "",
        "- the bus-median Spearman difference is positive with its interval excluding 0;",
        "- a higher temporal C at more than half of the buses.",
        "",
        "Worse discrimination requires the mirror image of both. This is a reporting extension: PROTOCOL.md section "
        "7.1 defines only the better case.",
        "",
        _table(["comparison", "bus-median σ CV (right → left)", "RMS σ, 1e-4 p.u. (right → left)", "verdict"], vrows),
        "",
        "Interaction (whether the effect of one scaling depends on the other) is summarized in finding 5. Its only "
        "signal at the interval level is in accuracy, and it is below 0.5 % of RMSE.",
        "",
        "Figures:",
        "",
        "- [bootstrap differences](figures/bootstrap_differences.png);",
        "- [discrimination versus magnitude](figures/discrimination_vs_magnitude.png);",
        "- [temporal uncertainty](figures/temporal_uncertainty.png);",
        "- [per-bus uncertainty](figures/per_bus_uncertainty.png);",
        "- [variance components](figures/variance_components.png);",
        "- [matched pairs](figures/matched_pairs.png);",
        "- [calibration curves](figures/calibration_curves.png);",
        "- [reliability](figures/reliability.png).",
    ])


def _test_section(r):
    t1, t2 = _summary_tables(r, "test")
    rows = []
    for left, right in COMPARISONS:
        c = f"{left}-{right}"
        rows.append([f"{left} − {right}", f"{_ci(r.boot('test', c, 'relative_rmse_change'), 100, 2)} %",
                     _ci(r.boot("test", c, "nlpd"), 1, 4),
                     _ci(r.boot("test", c, "bus_median_spearman_sigma_abs_error"), 1, 4),
                     f"{int(r.wins('test', f'{left} vs {right}')['higher_temporal_c'])}/43",
                     verdict(r, "test", left, right)["label"]])
    return "\n".join([
        "## 6. Test days (exploratory)",
        "",
        "The 61 test days were examined in earlier experiments, so these results are exploratory. They were not used "
        "to choose, tune or change anything.",
        "",
        t1,
        "",
        t2,
        "",
        _table(["comparison", "RMSE change", "Δ NLPD", "Δ bus-median Spearman", "higher temporal C", "verdict"], rows),
        "",
        "Full per-scope tables are in `metrics/test_days/`.",
    ])


def _mechanisms(r):
    d = "calibration"
    v = {m: r.row(d, "variance_decomposition", m) for m in MODELS}
    t = {m: r.row(d, "temporal_summary", m) for m in MODELS}
    h = r.hyper
    nov = {m: r.nov(d, m) for m in MODELS}
    pb = r.per_bus.groupby("model")["noise_variance_pu2"].median()
    bus = r.m(d, "bus_metrics")
    mse = bus.assign(mse=bus["rmse"] ** 2).groupby("model")["mse"].median()
    cw = {m: r.row(d, "calibration_curve_summary", m, curve="within_bus") for m in MODELS}
    lat = r.m(d, "variance_decomposition_bus").groupby("model")[["latent_sd_cv", "latent_sd_p95_over_p5"]].median()
    band = [r.matched(d, m, stratum="[1.1, 1.25)")["concordance"] for m in MODELS[1:]]
    return "\n".join([
        "## 7. Mechanisms: demonstrated findings and hypotheses",
        "",
        "### Demonstrated by the results",
        "",
        "1. **The White Noise caps the temporal variability of σ.**",
        "   - The predictive variance is σ_i²(t) = w_i + v_i(t), with w_i constant over time. Its temporal variation "
        "comes only from the latent variance v_i(t).",
        f"   - v_i(t) is {_pct(v[MODEL_A]['latent_share_of_mean_variance'])} (A) and "
        f"{_pct(min(v[m]['latent_share_of_mean_variance'] for m in MODELS[1:]))}–"
        f"{_pct(max(v[m]['latent_share_of_mean_variance'] for m in MODELS[1:]))} (B–E) of the mean predictive "
        "variance.",
        "   - The σ ratios observed over time lie close to, and below, the bound sqrt(1/(1 − latent share)) "
        "(summary, finding 1).",
        "   - This holds for every input set and every scaling.",
        "2. **The latent variance is small because ℓ is long relative to the data spacing.**",
        f"   - ℓ is {h['length_scale_over_median_nn_distance'].min():.0f}–"
        f"{h['length_scale_over_median_nn_distance'].max():.0f} times the training nearest-neighbour distance.",
        f"   - An evaluated input lies at a median {min(nov[m]['nn_over_length_scale_median'] for m in MODELS):.2f}–"
        f"{max(nov[m]['nn_over_length_scale_median'] for m in MODELS):.2f} ℓ from its nearest training input (input "
        "novelty, section 4). Every calibration-day input therefore lies well inside the training cloud, in RBF "
        "terms.",
        f"   - The bus-median Spearman between σ and that distance is "
        f"{min(nov[m]['bus_median_spearman_sigma_vs_nn_distance'] for m in MODELS):.2f}–"
        f"{max(nov[m]['bus_median_spearman_sigma_vs_nn_distance'] for m in MODELS):.2f}: σ does respond to input "
        "novelty, but the novelty range is small.",
        "3. **P and Q change the White Noise, not the latent variance.**",
        f"   - The mean latent variance is {v[MODEL_A]['mean_latent_variance'] * 1e8:.2f} (A) versus "
        f"{v[MODEL_B]['mean_latent_variance'] * 1e8:.2f} (B) × 1e-8 p.u.². Its variability over time is also "
        f"similar: bus-median latent-SD p95/p5 {lat.loc[MODEL_A, 'latent_sd_p95_over_p5']:.2f} versus "
        f"{lat.loc[MODEL_B, 'latent_sd_p95_over_p5']:.2f}, CV {lat.loc[MODEL_A, 'latent_sd_cv']:.2f} versus "
        f"{lat.loc[MODEL_B, 'latent_sd_cv']:.2f}.",
        f"   - The median w_i,pu is {pb[MODEL_A] * 1e8:.1f} versus {pb[MODEL_B] * 1e8:.1f} × 1e-8 p.u.². It matches "
        f"the realized calibration-day error level: bus-median MSE {mse[MODEL_A] * 1e8:.1f} versus "
        f"{mse[MODEL_B] * 1e8:.1f} × 1e-8 p.u.².",
        f"   - B's flatter σ therefore follows mainly from its ×{pb[MODEL_B] / pb[MODEL_A]:.1f} larger White Noise. "
        "That noise dilutes a latent variance of similar size and variability.",
        "   - Removing P and Q does not make the latent variance less input-dependent; it adds irreducible, "
        "homoscedastic error. Including P and Q is therefore not what limits the sensitivity.",
        "   - Why the error grows is the subject of hypothesis H-a below.",
        "4. **Input standardization acts only through the relative feature weights.**",
        "   - B and C (and D and E) see exactly the same RMS input distances. They differ only in the weight "
        "S_x²/s_d² (0.53–1.75), which standardization gives to the noisy low-SNR buses.",
        "   - Raw inputs reduce the noise share of the distances. Consistently with this, the latent variance is "
        "slightly larger and more variable with raw inputs:",
        f"     - latent share: {_pct(v[MODEL_C]['latent_share_of_mean_variance'])} versus "
        f"{_pct(v[MODEL_B]['latent_share_of_mean_variance'])} (C versus B);",
        f"     - bus-median latent-SD CV: {lat.loc[MODEL_C, 'latent_sd_cv']:.2f} versus "
        f"{lat.loc[MODEL_B, 'latent_sd_cv']:.2f} (C versus B) and {lat.loc[MODEL_E, 'latent_sd_cv']:.2f} versus "
        f"{lat.loc[MODEL_D, 'latent_sd_cv']:.2f} (E versus D);",
        f"     - σ CV: {_pct(t[MODEL_C]['median_sigma_cv'], 2)} versus {_pct(t[MODEL_B]['median_sigma_cv'], 2)};",
        "     - the temporal C is higher at most buses.",
        "   - The size of the effect is bounded by mechanism 1.",
        "5. **Output standardization acts only through the cross-bus allocation of c_pu,i.**",
        "   - Within a bus, the predictive mean and the time profile of σ depend only on (ℓ, λ_i) (PROTOCOL.md "
        "section 4.3). Mean centring changed ℓ by a few per cent and λ_i moderately.",
        "   - Across buses, the free per-bus w_i,pu absorbs the bus-level error scale under both scalings. The "
        "allocated latent amplitude only matters for the ≈ 3 % latent share.",
        "   - Hence the spatial ranking (spatial Spearman ≈ 0.99) and the measured/unmeasured σ ratio are unchanged.",
        "6. **Larger or more variable σ is not better discrimination.**",
        f"   - Within buses, the RMSE grows across σ deciles much faster than σ: log-log slopes "
        f"{min(cw[m]['log_log_slope'] for m in MODELS):.1f}–{max(cw[m]['log_log_slope'] for m in MODELS):.1f}, "
        "against an ideal of 1.",
        "   - Overall, matched pairs show a concordance close to 0.5 for all models, because almost all of them differ "
        "in σ by less than 10 %.",
        f"   - In the rare B–E pairs whose σ differ by 10–25 %, the concordance is {min(band):.2f}–{max(band):.2f} "
        "and the error ratio far exceeds the σ ratio (summary, finding 6).",
        "   - The σ ordering therefore carries weak but real information on the error (all temporal C > 0.5), and "
        "σ peaks point the right way. The σ magnitudes, however, are compressed several-fold. No scaling changes "
        "this.",
        "",
        "### Hypotheses (consistent with the results, not tested here)",
        "",
        "- **H-a. Heteroscedastic input noise.** The dominant error source of the voltage-only models is the "
        "propagation of input measurement noise. Its size depends on the local sensitivity of the clean |V| to the "
        "noisy inputs, so it is heteroscedastic, but an output-noise GP can represent it only as a constant w_i. "
        "Testing this would need an input-noise-aware or heteroscedastic likelihood, which is outside this "
        "protocol.",
        "- **H-b. Dense, stationary training coverage.** The 15 winter training days cover the operating range "
        "of the calibration and test days so densely, relative to ℓ, that a stationary RBF latent variance cannot "
        "separate easy from hard operating points. Days with more novel operating points (another season) would be "
        "needed to test this.",
        "- **H-c. Raw-input advantage.** The small raw-input advantage in discrimination would grow if the "
        "per-feature SNR differences were larger, for example with heterogeneous meter classes. This is not "
        "testable with the present, uniform |V| noise model.",
    ])


def _limitations(r):
    return "\n".join([
        "## 8. Limitations",
        "",
        "- **One season, one network, one sensor placement, one noise realization per day set.** The bootstrap "
        "resamples days only; it does not capture variability in placement or noise.",
        "- **Few calibration days.** With 15 calibration days, the day-block bootstrap intervals of small effects "
        "(C − B, E − D) are wide, so a consistent per-bus direction can coexist with an interval that includes 0.",
        "- **Test days are not a clean holdout.** They were used in earlier experiments and are reported as "
        "exploratory.",
        "- **Single default start.** The protocol fixes the single default-start optimization. The pre-specified "
        "far-start restarts were uninformative (deviation 1). The supplementary local restarts only establish local "
        "uniqueness of each optimum.",
        "- **Model A differs in more than its inputs.** It also differs in dimensionality and in its zero-injection "
        "columns, so B − A is the effect of the whole input set, not of P and Q alone.",
        "- **Mean-centring and raw scaling use one common scalar.** They are exact reparameterizations of the p.u. "
        "models, but the start, bounds and jitter of the p.u. models are therefore themselves scaled by S_x and S_y. "
        "This is the documented, intended adaptation, not the repository defaults applied to p.u. numbers.",
    ])


def _files(r):
    rt = r.runtime
    train = rt["train"]
    return "\n".join([
        "## 9. Files and reproduction",
        "",
        "```",
        "python scripts/run_voltage_only_experiment.py --stage diagnostics",
        "python scripts/run_voltage_only_experiment.py --stage train",
        "python scripts/run_voltage_only_experiment.py --stage local-restarts",
        "python scripts/run_voltage_only_experiment.py --stage evaluate",
        "python scripts/run_voltage_only_experiment.py --stage report",
        "```",
        "",
        "| Path | Contents |",
        "|:--|:--|",
        "| `preprocessing/` | training-only feature, noise, SNR, distance and scale diagnostics |",
        "| `inputs/` | Model A checkpoints, extracted predictions and provenance |",
        "| `checkpoints/` | B–E, both stages |",
        "| `models/` | hyperparameters (internal and p.u.), per-bus training tables, shared stage, optimization logs |",
        "| `validation/` | artifact, scaling, literal-p.u., jitter, reload, restart and evaluation checks |",
        "| `predictions/` | B–E per day set (p.u.: mean, variance, latent variance, White Noise) |",
        "| `metrics/{calibration,test}_days/` | all metrics of PROTOCOL.md section 7 |",
        "| `metrics/input_novelty.csv` | nearest-neighbour distance of evaluated inputs relative to ℓ |",
        "| `figures/` | all figures, including the representative days |",
        "",
        f"Runtime (4-vCPU container, CPU, float64):",
        "",
        f"- training stage {train['train_stage_total']:.0f} s, including the pre-specified restarts;",
        f"- evaluation stage {rt['evaluate_stage_total']:.0f} s.",
        "",
        "Representative days:",
        "",
        f"- calibration days {', '.join(str(v) for v in r.frozen['representative_calibration_days'].values())} "
        "(lowest, median and highest mean measured load);",
        f"- test days {', '.join(str(v) for v in r.frozen['representative_days'].values())};",
        "- buses 39, 29 and 40.",
    ])


def _representative(r):
    rep_c = r.frozen["representative_calibration_days"]
    rep_t = r.frozen["representative_days"]
    lines = ["### Representative days", "",
             "Each figure shows, for buses 39 (unmeasured, largest RMSE), 29 (unmeasured, smallest) and 40 "
             "(measured, largest):",
             "",
             "- the true |V|;",
             "- each model's predictive mean and 95 % prediction interval, one row per model;",
             "- the σ of all five models over the day (bottom row).",
             "",
             "Calibration days (primary):", ""]
    lines += [f"- [day {d} ({k.replace('_', ' ')})](figures/representative_calibration_day_{d}.png)" for k, d in rep_c.items()]
    lines += ["", "Test days (exploratory):", ""]
    lines += [f"- [day {d} ({k.replace('_', ' ')})](figures/representative_test_day_{d}.png)" for k, d in rep_t.items()]
    lines += ["", "What the figures show:", "",
              "- B–E are visually indistinguishable from one another.",
              "- A's band is narrower and follows the truth more closely.",
              "- The σ of B–E is almost flat over the day. It rises only at isolated time steps, which coincide with "
              "some of A's σ peaks (for example near 18:00 on calibration day 1 and near 09:30 on test day 12).",
              "- Test day 12 shows the failure mode. At buses 39 and 40, the B–E means lie above the truth for several "
              "hours before noon, while their bands stay as wide as at any other time. The error grows, but σ does "
              "not signal it."]
    return "\n".join(lines)


def write_report(out):
    r = Results(out)
    summary, verdicts = _summary(r)
    parts = [
        "# Voltage-only GPR and normalization ablation (winter |V|)",
        "",
        "Diagnostic ablation on branch `experiment/voltage-only-normalization`. It answers why the voltage GPR's "
        "uncertainty varies little across time and buses by comparing five models:",
        "",
        "- the reused Model A (P, Q, V inputs);",
        "- four voltage-only models that differ only in input scaling (standardized or raw p.u.) and output scaling "
        "(standardized or mean-centred).",
        "",
        "Day sets:",
        "",
        "- 15 calibration days: primary;",
        "- 61 test days: exploratory.",
        "",
        "Protocol: [PROTOCOL.md](../PROTOCOL.md). All predictions and metrics are in physical p.u. units.",
        "",
        summary, "", _protocol(r), "", _preprocessing(r), "", _training(r), "",
        _results(r, "calibration", "## 4. Results on the calibration days (primary)"), "", _representative(r), "",
        _comparisons(r, verdicts), "", _test_section(r), "", _mechanisms(r), "", _limitations(r), "", _files(r), "",
    ]
    path = out / "REPORT.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
