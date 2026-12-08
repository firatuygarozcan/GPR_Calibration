"""REPORT.md of the length-scale upper-bound experiment, generated only from the exported files of ``winter/``.

Every number in the report is read from the frozen record, the training tables, the metric CSVs or the prediction
arrays. The verdicts on the reading criteria are computed here from the bootstrap and matched-pair tables with the
rules of PROTOCOL.md section 7.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from ..two_stage.config import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, DAILY_RMS_Z_BAND, MATCH_DELTA_FACTOR
from .config import (LENGTH_SCALE_UPPER_BOUND, MODEL_B, MODEL_L, NON_INFERIORITY_RMSE, SOURCE_BRANCH,
                     SOURCE_COMMIT)

S = 1e4  # p.u. -> 1e-4 p.u.
DAY_SETS = {"calibration": "15 calibration days", "test": "61 test days"}
SCOPES = {"all_buses": "all 43", "unmeasured": "30 unmeasured", "measured": "13 measured"}
STRATA = ["[1, 1.1)", "[1.1, 1.25)", "[1.25, 1.5)", "[1.5, 2)", "[2, inf)"]
HIGH_STRATA = STRATA[2:]


def _f(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{d}f}"


def _pct(x, d=1, sign=False):
    return f"{100 * x:+.{d}f} %" if sign else f"{100 * x:.{d}f} %"


def _ci(row, scale=1.0, d=3):
    return f"{row['difference'] * scale:+.{d}f} [{row['ci95_low'] * scale:+.{d}f}, {row['ci95_high'] * scale:+.{d}f}]"


def _cell(value):
    return str(value).replace("|", "\\|")  # a literal | inside a cell would split the column


def _table(headers, rows):
    lines = ["| " + " | ".join(_cell(h) for h in headers) + " |",
             "|" + "|".join([":--"] + ["--:"] * (len(headers) - 1)) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


WORDS = {0: "none", 1: "one", 2: "two", 3: "all three"}
B_LABELS = {"nlpd": "NLPD", "crps": "CRPS", "abs_log_rms_z": "|log RMS z|"}


class Results:
    def __init__(self, out):
        self.out = out
        with open(out / "frozen_record.json", encoding="utf-8") as file:
            self.frozen = json.load(file)
        with open(out / "metrics" / "runtime.json", encoding="utf-8") as file:
            self.runtime = json.load(file)
        with open(out / "inputs" / "provenance.json", encoding="utf-8") as file:
            self.provenance = json.load(file)
        self.hyper = pd.read_csv(out / "models" / "hyperparameters.csv").set_index("model")
        self.shared = pd.read_csv(out / "models" / "shared_stage.csv").set_index("model")
        self.per_bus = pd.read_csv(out / "models" / "per_bus_training.csv")
        self._cache = {}

    def m(self, day_set, name):
        key = (day_set, name)
        if key not in self._cache:
            self._cache[key] = pd.read_csv(self.out / "metrics" / f"{day_set}_days" / f"{name}.csv")
        return self._cache[key]

    def pooled(self, day_set, model, scope="all_buses"):
        p = self.m(day_set, "pooled_metrics")
        return p[(p["model"] == model) & (p["scope"] == scope)].iloc[0]

    def boot(self, day_set, metric, scope="all_buses"):
        b = self.m(day_set, "bootstrap_differences")
        return b[(b["scope"] == scope) & (b["metric"] == metric)].iloc[0]

    def var(self, day_set, model, scope="all_buses"):
        v = self.m(day_set, "variance_decomposition")
        return v[(v["model"] == model) & (v["scope"] == scope)].iloc[0]

    def temporal(self, day_set, model, scope="all_buses"):
        t = self.m(day_set, "temporal_summary")
        return t[(t["model"] == model) & (t["scope"] == scope)].iloc[0]

    def calsum(self, day_set, model, scope="all_buses"):
        c = self.m(day_set, "calibration_summary")
        return c[(c["model"] == model) & (c["scope"] == scope)].iloc[0]

    def curve(self, day_set, model, curve, scope="all_buses"):
        c = self.m(day_set, "calibration_curve_summary")
        return c[(c["model"] == model) & (c["scope"] == scope) & (c["curve"] == curve)].iloc[0]

    def matched(self, day_set, model, stratum="overall", scope="all_buses", subset="all_pairs"):
        p = self.m(day_set, "matched_pairs_pooled")
        rows = p[(p["model"] == model) & (p["scope"] == scope) & (p["subset"] == subset)
                 & (p["sigma_ratio_stratum"] == stratum)]
        return rows.iloc[0]

    def wins(self, day_set, scope="all_buses"):
        w = self.m(day_set, "bus_wins")
        return w[w["scope"] == scope].iloc[0]

    def arrays(self, day_set):
        with np.load(self.out / "inputs" / f"model_b_{day_set}.npz") as b, \
                np.load(self.out / "predictions" / f"l18_{day_set}.npz") as lz:
            return {k: b[k] for k in b.files}, {k: lz[k] for k in lz.files}


# ---------------------------------------------------------------------------
# Reading criteria (PROTOCOL.md section 7)
# ---------------------------------------------------------------------------


def criteria(r, day_set):
    rmse = r.boot(day_set, "relative_rmse_change")
    a = bool(rmse["ci95_high"] <= NON_INFERIORITY_RMSE)
    b_parts = {m: bool(r.boot(day_set, m)["ci95_low"] > 0) for m in ("nlpd", "crps", "abs_log_rms_z")}
    b = not any(b_parts.values())
    sp = r.boot(day_set, "bus_median_spearman_sigma_abs_error")
    c1 = bool(sp["difference"] > 0 and sp["ci95_low"] > 0)
    conc = {m: float(r.matched(day_set, m)["concordance"]) for m in (MODEL_B, MODEL_L)}
    c2 = conc[MODEL_L] > conc[MODEL_B]
    ratio = {m: float(r.matched(day_set, m)["log_r_over_log_s"]) for m in (MODEL_B, MODEL_L)}
    c3 = ratio[MODEL_L] >= ratio[MODEL_B]
    return {"a": a, "rmse": rmse, "b": b, "b_parts": b_parts, "c": c1 and c2 and c3, "c1": c1, "c2": c2, "c3": c3,
            "spearman": sp, "concordance": conc, "ratio": ratio, "conclusion": a and b and c1 and c2 and c3}


def _yes(flag):
    return "met" if flag else "**not met**"


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _summary(r):
    hb, hl = r.hyper.loc[MODEL_B], r.hyper.loc[MODEL_L]
    t = "test"
    pb, pl = r.pooled(t, MODEL_B), r.pooled(t, MODEL_L)
    crit = {d: criteria(r, d) for d in DAY_SETS}
    ct = crit[t]
    vb, vl = r.var(t, MODEL_B), r.var(t, MODEL_L)
    tb, tl = r.temporal(t, MODEL_B), r.temporal(t, MODEL_L)
    wins = r.wins(t)
    w_ratio = _w_ratio(r)
    share_hi = {m: _high_share(r, t, m) for m in (MODEL_B, MODEL_L)}
    cb_w, cl_w = r.curve(t, MODEL_B, "within_bus"), r.curve(t, MODEL_L, "within_bus")
    lines = [
        "## Summary",
        "",
        f"- **The bound is active.** The optimizer ends at ℓ = {hl['length_scale']:.3f}, on the upper bound, with "
        f"∂LML/∂log ℓ = {hl['dlml_dlog_length_scale']:+.0f} (the shared-noise stage also ends on the bound, "
        f"{r.shared.loc[MODEL_L, 'dlml_dlog_length_scale']:+.0f}). L18 is therefore the LML maximum on ℓ = 18 with "
        f"c and w_i free. Its training LML is {hb['log_marginal_likelihood'] - hl['log_marginal_likelihood']:.1f} "
        f"nats below B's.",
        f"- **How c and w adapt.** The signal variance falls from c = {hb['constant_value']:.2f} to "
        f"{hl['constant_value']:.2f} (×{hl['constant_value'] / hb['constant_value']:.2f}), while c/ℓ², the prior "
        f"variance of the latent function's slope, changes much less "
        f"(×{(hl['constant_value'] / hl['length_scale'] ** 2) / (hb['constant_value'] / hb['length_scale'] ** 2):.2f}). "
        f"{int((w_ratio < 1).sum())} of 43 White Noise variances fall slightly (median ratio L18/B "
        f"{w_ratio.median():.3f}, range "
        f"{w_ratio.min():.3f}–{w_ratio.max():.3f}). The effective degrees of freedom per output rise from "
        f"{hb['effective_dof_median']:.0f} to {hl['effective_dof_median']:.0f} (median).",
        f"- **Uncertainty becomes more input-dependent but not larger.** On the test days the latent share of the "
        f"mean predictive variance rises from {_pct(vb['latent_share_of_mean_variance'])} to "
        f"{_pct(vl['latent_share_of_mean_variance'])}, and the median per-bus coefficient of variation of σ over time "
        f"from {_pct(tb['median_sigma_cv'])} to {_pct(tl['median_sigma_cv'])}. The RMS σ changes by only "
        f"{_pct(pl['rms_std'] / pb['rms_std'] - 1, 1, True)}.",
        f"- **σ tracks the error slightly better.** The bus-median Spearman(σ, |e|) rises from "
        f"{tb['median_spearman_sigma_abs_error']:.3f} to {tl['median_spearman_sigma_abs_error']:.3f} "
        f"(difference {_ci(ct['spearman'])}), and it is higher on {int(wins['higher_spearman_sigma_abs_error'])} of "
        f"43 buses. In matched predictions, L18's predicted increases are realized more closely in the strata with a "
        f"σ ratio of 1.25 or more. However, these strata hold only {_pct(share_hi[MODEL_L])} of L18's pairs, and the "
        f"overall concordance stays at chance: {ct['concordance'][MODEL_B]:.4f} for B and "
        f"{ct['concordance'][MODEL_L]:.4f} for L18.",
        f"- **Accuracy and calibration deteriorate.** The test-day RMSE rises by "
        f"{_ci(ct['rmse'], 100, 2)} % (95 % interval). NLPD rises by {_ci(r.boot(t, 'nlpd'), 1, 4)} and CRPS by "
        f"{_pct(pl['crps'] / pb['crps'] - 1, 1, True)}. RMS z rises from {pb['z_rms']:.3f} to {pl['z_rms']:.3f}. L18 "
        f"has a lower RMSE on {int(wins['lower_rmse'])} of 43 buses, a lower NLPD on {int(wins['lower_nlpd'])} and a "
        f"lower CRPS on {int(wins['lower_crps'])}.",
        f"- **The variation of σ is still far too small.** Within each bus, the top σ decile predicts "
        f"{cl_w['rms_sigma_top_over_bottom_bin']:.2f}× the bottom decile's RMS σ (B: "
        f"{cb_w['rms_sigma_top_over_bottom_bin']:.2f}×), while the realized RMSE ratio is "
        f"{cl_w['rmse_top_over_bottom_bin']:.2f}× (B: {cb_w['rmse_top_over_bottom_bin']:.2f}×).",
        f"- **Pre-registered reading (61 test days, all buses).** (a) accuracy: {_yes(ct['a'])}; (b) probabilistic "
        f"quality: {_yes(ct['b'])}; (c) more informative uncertainty: {_yes(ct['c'])} "
        f"({WORDS[int(ct['c1']) + int(ct['c2']) + int(ct['c3'])]} of its three parts met). The conclusion \"restricting ℓ to ≤ 18 gives more informative uncertainty without sacrificing "
        f"accuracy or calibration\" is **{'supported' if ct['conclusion'] else 'not supported'}**. The 15 "
        f"calibration days point the same way: (a) {_yes(crit['calibration']['a'])}, (b) "
        f"{_yes(crit['calibration']['b'])}, (c) {_yes(crit['calibration']['c'])}.",
        "",
        "**Answer to the research question.** A smaller ℓ makes the predictive σ vary more with the operating "
        "condition, and this variation is partly informative: it ranks errors better on every bus. The gain is small, "
        "and it comes with a significant loss of point accuracy and of the probabilistic scores. The model does not "
        "become more uncertain overall. Instead, the optimizer lowers c and the White Noise and moves part of the "
        "predictive variance from the constant noise term to the input-dependent latent term. The constrained model "
        "is less supported by the training data (lower LML), and the held-out days confirm the loss.",
    ]
    return "\n".join(lines), crit


def _w_ratio(r):
    b = r.per_bus[r.per_bus["model"] == MODEL_B].set_index("bus")
    lt = r.per_bus[r.per_bus["model"] == MODEL_L].set_index("bus").loc[b.index]
    return lt["noise_level"] / b["noise_level"]


def _high_share(r, day_set, model):
    total = r.matched(day_set, model)["n_pairs"]
    high = sum(r.matched(day_set, model, s)["n_pairs"] for s in HIGH_STRATA)
    return float(high / total)


def _setup(r):
    f = r.frozen
    checks = r.provenance.get("checks", {})
    n_checks = sum(1 for v in checks.values() if v is not False)
    return "\n".join([
        "## 1. Setup and verification",
        "",
        "The configuration is Model B (`GP1`) of `experiment/two-stage-residual-gp`, unchanged:",
        "",
        "- winter |V| at the 43 non-reference buses;",
        "- the 15 training / 15 calibration / 61 test day split;",
        "- the same input features, sensors, measurement-noise realizations and normalization;",
        "- exact-zero P/Q at buses 2, 15, 18 and 38;",
        "- a shared isotropic RBF kernel c·RBF(ℓ) with a per-bus White Noise w_i;",
        "- the repository's two-stage fit: a shared-noise GP from c = 1, ℓ = 1, w = 1e-3, then the per-output-noise "
        "GP warm-started from it.",
        "",
        "The full specification is in [PROTOCOL.md](../PROTOCOL.md), committed before training.",
        "",
        f"**Baseline reuse.** B was not retrained. Its checkpoints and prediction arrays were read from "
        f"`{SOURCE_BRANCH}` at `{SOURCE_COMMIT[:7]}`. The following checks passed "
        f"({n_checks} recorded in `inputs/provenance.json`):",
        "",
        "- the checkpoint, frozen-record and manifest hashes;",
        "- the split, ZI buses, sensors and bus order;",
        "- bit-identical rebuilt targets;",
        "- exactly-zero ZI inputs;",
        "- B's calibration-day and test-day means and variances, which the checkpoint reproduces bit-identically.",
        "",
        "L18's scaled training inputs, normalized targets, scaler and normalization are bit-identical to B's "
        "(`validation/training_checks.json`), so the two models differ only in their hyperparameters. The L18 "
        "checkpoints and training diagnostics were written to `frozen_record.json` before any held-out prediction of "
        "L18. The evaluation stage verifies the protocol hash and all checkpoint hashes.",
        "",
        f"**Matching tolerance.** δ_i = {MATCH_DELTA_FACTOR} · RMSE_dev,i of B, taken from the source frozen record. "
        f"It is the same for both models: {min(f['matching_delta_pu']) * S:.2f}–{max(f['matching_delta_pu']) * S:.2f} "
        "× 1e-4 p.u.",
    ])


def _training(r):
    hb, hl = r.hyper.loc[MODEL_B], r.hyper.loc[MODEL_L]
    sb, sl = r.shared.loc[MODEL_B], r.shared.loc[MODEL_L]
    fr = r.frozen["training_summary"]
    pb = r.per_bus[r.per_bus["model"] == MODEL_B].set_index("bus")
    pl = r.per_bus[r.per_bus["model"] == MODEL_L].set_index("bus").loc[pb.index]
    n_train, n_out = int(hb["n_train"]), int(hb["n_outputs"])
    slope = {m: r.hyper.loc[m, "constant_value"] / r.hyper.loc[m, "length_scale"] ** 2 for m in (MODEL_B, MODEL_L)}
    rows = [
        ["length scale ℓ", f"{hb['length_scale']:.3f}", f"{hl['length_scale']:.3f}"],
        ["ℓ on the upper bound (rtol 1e-5)", str(bool(hb["length_scale_at_upper"])), str(bool(hl["length_scale_at_upper"]))],
        ["∂LML/∂log ℓ at the solution", f"{hb['dlml_dlog_length_scale']:+.3f}", f"{hl['dlml_dlog_length_scale']:+.1f}"],
        ["signal variance c (normalized)", f"{hb['constant_value']:.3f}", f"{hl['constant_value']:.3f}"],
        ["c/ℓ² (prior slope variance)", f"{slope[MODEL_B]:.5f}", f"{slope[MODEL_L]:.5f}"],
        ["w_i median (min–max), normalized",
         f"{hb['noise_level_median']:.4f} ({hb['noise_level_min']:.4f}–{hb['noise_level_max']:.4f})",
         f"{hl['noise_level_median']:.4f} ({hl['noise_level_min']:.4f}–{hl['noise_level_max']:.4f})"],
        ["w_i median, 1e-8 p.u.²", f"{pb['noise_variance_pu2'].median() * 1e8:.2f}",
         f"{pl['noise_variance_pu2'].median() * 1e8:.2f}"],
        ["w_i/(c + w_i) median", f"{pb['noise_share_of_prior_variance'].median():.4f}",
         f"{pl['noise_share_of_prior_variance'].median():.4f}"],
        ["max |∂LML/∂log c|, max |∂LML/∂log w_i|",
         f"{abs(hb['dlml_dlog_constant_value']):.3f}, {hb['max_abs_dlml_dlog_noise']:.3f}",
         f"{abs(hl['dlml_dlog_constant_value']):.3f}, {hl['max_abs_dlml_dlog_noise']:.3f}"],
        ["training LML (43 outputs)", f"{hb['log_marginal_likelihood']:.2f}", f"{hl['log_marginal_likelihood']:.2f}"],
        ["  data fit −½ Σ yᵀK⁻¹y", f"{hb['lml_data_fit']:.2f}", f"{hl['lml_data_fit']:.2f}"],
        ["  complexity −½ Σ log|K_i|", f"{hb['lml_complexity']:.2f}", f"{hl['lml_complexity']:.2f}"],
        ["  constant −(nT/2) log 2π", f"{hb['lml_constant']:.2f}", f"{hl['lml_constant']:.2f}"],
        ["effective dof per output, median (min–max)",
         f"{hb['effective_dof_median']:.1f} ({hb['effective_dof_min']:.1f}–{hb['effective_dof_max']:.1f})",
         f"{hl['effective_dof_median']:.1f} ({hl['effective_dof_min']:.1f}–{hl['effective_dof_max']:.1f})"],
        ["eigenvalues of c·R above the median w_i", f"{int(hb['signal_eigenvalues_above_median_noise'])}",
         f"{int(hl['signal_eigenvalues_above_median_noise'])}"],
        ["share of the 10 largest eigenvalues", f"{hb['signal_eigenvalue_share_top10']:.3f}",
         f"{hl['signal_eigenvalue_share_top10']:.3f}"],
        ["shared-noise stage: ℓ, c, w", f"{sb['length_scale']:.2f}, {sb['constant_value']:.3f}, {sb['noise_level']:.4f}",
         f"{sl['length_scale']:.2f}, {sl['constant_value']:.3f}, {sl['noise_level']:.4f}"],
        ["shared-noise stage: LML, ∂LML/∂log ℓ", f"{sb['log_marginal_likelihood']:.1f}, {sb['dlml_dlog_length_scale']:+.3f}",
         f"{sl['log_marginal_likelihood']:.1f}, {sl['dlml_dlog_length_scale']:+.1f}"],
        ["per-output stage: L-BFGS-B iterations, converged",
         f"{fr[MODEL_B]['optimizer']['n_iterations']}, {fr[MODEL_B]['optimizer']['success']}",
         f"{fr[MODEL_L]['optimizer']['n_iterations']}, {fr[MODEL_L]['optimizer']['success']}"],
    ]
    d_lml = hl["log_marginal_likelihood"] - hb["log_marginal_likelihood"]
    d_fit = hl["lml_data_fit"] - hb["lml_data_fit"]
    d_cx = hl["lml_complexity"] - hb["lml_complexity"]
    w_ratio = _w_ratio(r)
    d_bus = pl["lml"] - pb["lml"]
    bus = r.m("test", "bus_metrics")
    rb = bus[bus["model"] == MODEL_B].set_index("bus")["rmse"]
    rl = bus[bus["model"] == MODEL_L].set_index("bus")["rmse"].loc[rb.index]
    worst = set(int(v) for v in (rl / rb - 1).sort_values(ascending=False).index[:9])
    pos_and_worst = worst & set(int(v) for v in d_bus[d_bus > 0].index)
    return "\n".join([
        "## 2. The single change and the training diagnostics",
        "",
        f"`length_scale_bounds = (1e-2, {LENGTH_SCALE_UPPER_BOUND:g})` replaces the default (1e-2, 1e3). It is used in "
        "both the shared-noise and the per-output-noise optimization. Starts, c bounds and w bounds are unchanged, "
        "and ℓ is not fixed.",
        "",
        _table(["training data only", "B", "L18"], rows),
        "",
        "Figure: [training diagnostics](figures/training_diagnostics.png). It shows:",
        "",
        "- the per-bus w_i;",
        "- the effective dof;",
        "- the per-bus change of the LML terms;",
        "- the eigenvalue spectrum of c·R.",
        "",
        "![training diagnostics](figures/training_diagnostics.png)",
        "",
        "**Length scale.** Both stages end on the bound with a large positive gradient. Left free, the LML would "
        "increase ℓ, back towards B's 36.98.",
        "",
        "- The per-output stage starts at the shared-stage optimum, already on the bound, and does not leave it.",
        "- L18 is therefore equivalent to fixing ℓ = 18 and optimizing c and w_i. With this single start, the "
        "constraint does not lead the optimizer to a different interior optimum.",
        "",
        f"**Signal variance and White Noise.** c falls by a factor {hb['constant_value'] / hl['constant_value']:.1f}. "
        f"For the RBF kernel c·exp(−r²/2ℓ²), the prior variance of the latent function's derivative along any input "
        f"direction is c/ℓ² (Rasmussen & Williams 2006, §9.4). c/ℓ² changes by only a factor "
        f"{slope[MODEL_L] / slope[MODEL_B]:.2f}.",
        "",
        "- The standardized inputs of the training days span a small range relative to both length scales. In "
        "that range, the data mainly constrain the local slope of the function, not its amplitude. The optimizer "
        "keeps the slope scale and lowers the amplitude.",
        f"- The White Noise is nearly unchanged: L18/B = {w_ratio.median():.3f} (median), between "
        f"{w_ratio.min():.3f} and {w_ratio.max():.3f} on every bus.",
        "- w_i is not used to absorb the added flexibility. It falls slightly because the more flexible latent "
        "function explains slightly more of the training targets.",
        "",
        f"**LML decomposition.** The LML of L18 is {-d_lml:.1f} nats lower. Almost all of the difference is in the "
        f"complexity term, which changes by {d_cx:+.1f} nats; the data-fit term changes by {d_fit:+.2f} nats.",
        "",
        "This equality is not an empirical finding:",
        "",
        f"- At any stationary point where c and all w_i are free and inside their bounds, scaling every K_i by a "
        "common factor leaves the LML stationary.",
        f"- This forces Σ_i y_iᵀK_i⁻¹y_i = nT, so the data-fit term equals −nT/2 = {-n_train * n_out / 2:.0f} for "
        "every such optimum.",
        "- The decomposition therefore cannot show \"equal fit, more complexity\". With a free signal scale, the LML "
        "comparison reduces to the log-determinant of the optimally rescaled covariance.",
        "",
        "What it does show:",
        "",
        "- At ℓ = 18 the prior that best explains the targets is less concentrated:",
        f"  - {int(hl['signal_eigenvalues_above_median_noise'])} instead of "
        f"{int(hb['signal_eigenvalues_above_median_noise'])} eigenvalues exceed the median noise level;",
        f"  - the effective dof rise from {hb['effective_dof_median']:.0f} to {hl['effective_dof_median']:.0f} per "
        "output.",
        "- This prior is less probable under the marginal likelihood, which is the usual Occam reading of the LML "
        "(Rasmussen & Williams 2006, §5.4.1).",
        f"- Per bus, ΔLML lies between {d_bus.min():+.1f} and {d_bus.max():+.1f} nats. It is positive on "
        f"{int((d_bus > 0).sum())} buses ({', '.join(str(b) for b in d_bus[d_bus > 0].index)}).",
        "- These per-bus terms are evaluated at each model's joint optimum. They are not separate per-bus fits, "
        "because the shared c and ℓ couple all outputs and only the sum is optimized.",
        (f"- These are exactly the {len(worst)} buses with the largest held-out RMSE increase (section 3.3)."
         if pos_and_worst == worst == set(int(v) for v in d_bus[d_bus > 0].index) else
         f"- {len(pos_and_worst)} of them are among the {len(worst)} buses with the largest held-out RMSE increase "
         "(section 3.3).") + " A higher per-bus training LML term therefore does not mean better held-out accuracy "
        "at that bus.",
    ])


def _pooled_table(r, day_set):
    rows = []
    for scope, label in SCOPES.items():
        for model in (MODEL_B, MODEL_L):
            p = r.pooled(day_set, model, scope)
            rows.append([label, model, _f(p["rmse"] * S, 3), _f(p["mae"] * S, 3), _f(p["bias"] * S, 3),
                         _f(p["nlpd"], 4), _f(p["nlpd_median"], 4), _f(p["crps"] * S, 4), _f(p["z_rms"], 3),
                         _pct(p["coverage_50"]), _pct(p["coverage_80"]), _pct(p["coverage_90"]), _pct(p["coverage_95"]),
                         _pct(p["coverage_99"]), _f(p["mean_interval_width_95"] * S, 2), _pct(p["mace"], 2),
                         _f(p["rms_std"] * S, 3)])
    return _table(["buses", "model", "RMSE", "MAE", "bias", "NLPD", "median NLPD", "CRPS", "RMS z", "cov50", "cov80",
                   "cov90", "cov95", "cov99", "width95", "MACE", "RMS σ"], rows)


def _results_scores(r):
    boot_rows = []
    metrics = [("relative_rmse_change", "relative RMSE change (%)", 100, 2),
               ("relative_mae_change", "relative MAE change (%)", 100, 2),
               ("nlpd", "Δ NLPD (nats)", 1, 4), ("crps", "Δ CRPS (1e-4 p.u.)", S, 4),
               ("abs_log_rms_z", "Δ |log RMS z|", 1, 4), ("abs_coverage95_error", "Δ |cov95 − 0.95| (pp)", 100, 2),
               ("mace", "Δ MACE (pp)", 100, 2),
               ("bus_median_spearman_sigma_abs_error", "Δ bus-median Spearman(σ, |e|)", 1, 4)]
    for day_set, title in DAY_SETS.items():
        for metric, label, scale, d in metrics:
            boot_rows.append([title, label] + [_ci(r.boot(day_set, metric, s), scale, d) for s in SCOPES])
    t = "test"
    pb, pl = r.pooled(t, MODEL_B), r.pooled(t, MODEL_L)
    um = {s: r.boot(t, "relative_rmse_change", s)["difference"] for s in SCOPES}
    cb, cl = r.pooled("calibration", MODEL_B), r.pooled("calibration", MODEL_L)
    return "\n".join([
        "## 3. Results",
        "",
        "The 61 test days are the primary set. The 15 calibration days are a second held-out set; neither model was "
        "trained or tuned on them. Units: RMSE, MAE, bias, CRPS, widths and σ are in 1e-4 p.u. NLPD is in nats for |V| "
        "in p.u. Coverage uses central Gaussian intervals; MACE is the mean absolute coverage error over the 50/80/90/"
        "95/99 % levels.",
        "",
        "### 3.1 Accuracy, probabilistic scores, coverage and widths",
        "",
        "**61 test days**",
        "",
        _pooled_table(r, "test"),
        "",
        "**15 calibration days**",
        "",
        _pooled_table(r, "calibration"),
        "",
        f"- **Accuracy.** L18's RMSE is higher in every scope and on both day sets. On the test days it is "
        f"{_pct(um['unmeasured'], 1, True)} at unmeasured buses and {_pct(um['measured'], 1, True)} at measured "
        "buses.",
        f"- **Interval widths.** The 95 % width changes by "
        f"{_pct(pl['mean_interval_width_95'] / pb['mean_interval_width_95'] - 1, 1, True)}, while the RMSE grows by "
        f"{_pct(pl['rmse'] / pb['rmse'] - 1, 1, True)}. RMS z therefore increases and the coverage falls slightly at "
        "every level on the test days.",
        f"- **Calibration days.** There B's σ was slightly too large (RMS z {cb['z_rms']:.3f}, underconfident), "
        f"and L18's larger errors move RMS z to {cl['z_rms']:.3f}. This is an accident of B's starting point, not "
        "better calibrated uncertainty: NLPD and CRPS are still significantly worse.",
        "",
        "**Day-block bootstrap (L18 − B).** Paired; observed difference [95 % percentile interval] from "
        f"{BOOTSTRAP_REPLICATES} resamples of days (seed {BOOTSTRAP_SEED}). Positive means L18 is worse, except for "
        "the Spearman row.",
        "",
        _table(["day set", "quantity"] + [f"{v} buses" for v in SCOPES.values()], boot_rows),
        "",
        "![bootstrap differences](figures/bootstrap_differences.png)",
        "",
        "![reliability](figures/reliability.png)",
    ])


def _results_variance(r):
    rows = []
    for day_set, title in DAY_SETS.items():
        for scope, label in SCOPES.items():
            for model in (MODEL_B, MODEL_L):
                v = r.var(day_set, model, scope)
                rows.append([title, label, model, _f(v["mean_latent_variance"] * 1e8, 3),
                             _f(v["mean_noise_variance"] * 1e8, 3), _f(v["mean_predictive_variance"] * 1e8, 3),
                             _pct(v["latent_share_of_mean_variance"]), _pct(v["median_latent_share"]),
                             _pct(v["p95_latent_share"])])
    vb, vl = r.var("test", MODEL_B), r.var("test", MODEL_L)
    return "\n".join([
        "### 3.2 Latent versus residual (White Noise) variance",
        "",
        "σ² = v_lat + w_i. Only v_lat can vary with the input. Variances are in 1e-8 p.u.². The latent share is "
        "mean(v_lat)/mean(σ²); the median and p95 are taken over all timesteps and buses of v_lat/σ².",
        "",
        _table(["day set", "buses", "model", "mean v_lat", "mean w_i", "mean σ²", "latent share", "median v_lat/σ²",
                "p95 v_lat/σ²"], rows),
        "",
        "Test days:",
        "",
        f"- **Mean latent variance:** ×{vl['mean_latent_variance'] / vb['mean_latent_variance']:.2f}.",
        f"- **Mean White Noise variance:** ×{vl['mean_noise_variance'] / vb['mean_noise_variance']:.3f}.",
        f"- **Total:** ×{vl['mean_predictive_variance'] / vb['mean_predictive_variance']:.3f}.",
        "",
        "With a shorter ℓ, a held-out input is less correlated with the training inputs, so less latent variance is "
        "explained away. The lower w_i almost exactly offsets this increase. As a result, the predictive "
        "uncertainty is redistributed towards the input-dependent part rather than increased. The White Noise "
        "still dominates σ² in both models.",
        "",
        "![variance components](figures/variance_components.png)",
    ])


def _results_bus_daily(r):
    rows = []
    for day_set, title in DAY_SETS.items():
        for scope, label in SCOPES.items():
            for model in (MODEL_B, MODEL_L):
                c = r.calsum(day_set, model, scope)
                rows.append([title, label, model, _f(c["bus_mean_abs_log_rms_z"], 4),
                             f"{c['bus_min_rms_z']:.3f}–{c['bus_max_rms_z']:.3f}",
                             _pct(c["bus_mean_abs_coverage95_error"], 2),
                             f"{100 * c['bus_min_coverage95']:.1f}–{100 * c['bus_max_coverage95']:.1f} %",
                             _f(c["day_mean_abs_log_rms_z"], 4), _pct(c["day_fraction_rms_z_in_band"]),
                             f"{c['day_min_rms_z']:.3f}–{c['day_max_rms_z']:.3f}", _pct(c["day_min_coverage95"]),
                             _f(c["day_spearman_rms_std_vs_rmse_scope"], 3),
                             _f(c["day_spearman_rms_std_vs_rmse_bus_median"], 3)])
    win_rows = []
    for day_set, title in DAY_SETS.items():
        for scope, label in SCOPES.items():
            w = r.wins(day_set, scope)
            win_rows.append([title, label] + [f"{int(w[k])}/{int(w['n_buses'])}" for k in
                                              ("lower_rmse", "lower_nlpd", "lower_crps", "rms_z_closer_to_1",
                                               "coverage95_closer", "higher_spearman_sigma_abs_error")])
    bus = r.m("test", "bus_metrics")
    b = bus[bus["model"] == MODEL_B].set_index("bus")
    lt = bus[bus["model"] == MODEL_L].set_index("bus").loc[b.index]
    d_rmse = (lt["rmse"] / b["rmse"] - 1).sort_values(ascending=False)
    top = sorted(int(v) for v in d_rmse.index[:9])
    pw = r.per_bus[r.per_bus["model"] == MODEL_B].set_index("bus")["noise_variance_pu2"]
    top_w = set(int(v) for v in pw.sort_values(ascending=False).index[:9])
    rho = stats.spearmanr(d_rmse.loc[pw.index], pw).statistic
    zmin_top = float(b.loc[top, "z_rms"].min())
    daily = r.m("test", "daily_metrics")
    dl = daily[(daily["model"] == MODEL_L) & (daily["scope"] == "all_buses")]
    sigma_spread = dl["rms_std"].max() / dl["rms_std"].min()
    rmse_spread = dl["rmse"].max() / dl["rmse"].min()
    meas = {s: (r.boot("test", "relative_rmse_change", s)["difference"],
                r.boot("test", "bus_median_spearman_sigma_abs_error", s)["difference"]) for s in ("unmeasured", "measured")}
    low, high = DAILY_RMS_Z_BAND
    return "\n".join([
        "### 3.3 Per-bus and daily calibration; measured versus unmeasured buses",
        "",
        f"Bus columns summarize the per-bus metrics. Day columns summarize the daily metrics of each scope. \"days in "
        f"band\" is the share of days with RMS z in [{low}, {high}]. The last two columns give the across-day "
        "Spearman correlation between daily RMS σ and daily RMSE: pooled over the scope, and as the median over "
        "buses.",
        "",
        _table(["day set", "buses", "model", "bus mean abs log RMS z", "bus RMS z range", "bus mean abs cov95 error",
                "bus cov95 range", "day mean abs log RMS z", "days in band", "day RMS z range", "min daily cov95",
                "day ρ(RMS σ, RMSE)", "bus-median day ρ"], rows),
        "",
        "Number of buses on which L18 is better than B:",
        "",
        _table(["day set", "buses", "lower RMSE", "lower NLPD", "lower CRPS", "RMS z closer to 1", "cov95 closer to 95 %",
                "higher Spearman(σ, abs e)"], win_rows),
        "",
        f"- **Where the loss is.** It is not uniform. The nine buses with the largest relative RMSE increase on the "
        f"test days are {', '.join(str(v) for v in top)} (+{100 * d_rmse.iloc[8]:.1f} to +{100 * d_rmse.iloc[0]:.1f} "
        f"%; median over all buses {_pct(d_rmse.median(), 1, True)}). {len(top_w & set(top))} of them are among the "
        f"nine buses with the largest White Noise variance (bus-level Spearman between the RMSE increase and B's w_i: "
        f"{rho:.2f}).",
        f"- **Calibration on those buses.** There B is already overconfident (test RMS z ≥ {zmin_top:.3f}), and L18 "
        "more so.",
        f"- **Measured versus unmeasured.** Both groups change in the same direction and by a similar amount. The "
        f"test-day RMSE increase is {_pct(meas['unmeasured'][0], 1, True)} at unmeasured and "
        f"{_pct(meas['measured'][0], 1, True)} at measured buses. The Spearman gain is "
        f"{meas['unmeasured'][1]:+.3f} and {meas['measured'][1]:+.3f}.",
        f"- **Across days.** The daily RMS σ of L18 follows the daily RMSE more closely (ρ in the last two columns). "
        f"However, on the test days L18's daily RMS σ spans only a factor {sigma_spread:.2f} (max/min), while its "
        f"daily RMSE spans a factor {rmse_spread:.2f} (figure below).",
        "",
        "![bus calibration](figures/bus_calibration.png)",
        "",
        "![daily calibration](figures/daily_calibration.png)",
    ])


def _results_temporal(r):
    rows = []
    for day_set, title in DAY_SETS.items():
        for scope, label in SCOPES.items():
            for model in (MODEL_B, MODEL_L):
                t = r.temporal(day_set, model, scope)
                rows.append([title, label, model, _pct(t["median_sigma_cv"]), _f(t["median_sigma_p95_over_p5"], 3),
                             _f(t["median_spearman_sigma_abs_error"], 4),
                             f"{t['min_spearman_sigma_abs_error']:.3f}–{t['max_spearman_sigma_abs_error']:.3f}",
                             f"{int(t['n_buses_spearman_positive'])}/{int(t['n_buses'])}"])
    curve_rows = []
    for day_set, title in DAY_SETS.items():
        for curve in ("pooled", "within_bus"):
            for model in (MODEL_B, MODEL_L):
                c = r.curve(day_set, model, curve)
                curve_rows.append([title, curve.replace("_", " "), model, _f(c["ence"], 4),
                                   _f(c["per_bus_mean_ence"], 4) if curve == "within_bus" else "–",
                                   _f(c["rms_sigma_top_over_bottom_bin"], 3), _f(c["rmse_top_over_bottom_bin"], 3),
                                   f"{c['min_rmse_over_rms_sigma']:.3f}–{c['max_rmse_over_rms_sigma']:.3f}"])
    cb_w, cl_w = r.curve("test", MODEL_B, "within_bus"), r.curve("test", MODEL_L, "within_bus")
    cb_p, cl_p = r.curve("test", MODEL_B, "pooled"), r.curve("test", MODEL_L, "pooled")
    cbc, clc = r.curve("calibration", MODEL_B, "within_bus"), r.curve("calibration", MODEL_L, "within_bus")
    return "\n".join([
        "### 3.4 Temporal uncertainty variability",
        "",
        "These quantities are computed per bus over all timesteps of the day set; the table gives medians over buses.",
        "",
        _table(["day set", "buses", "model", "median σ CV", "median σ p95/p5", "median Spearman(σ, abs e)",
                "Spearman range", "buses with ρ > 0"], rows),
        "",
        "![temporal uncertainty](figures/temporal_uncertainty.png)",
        "",
        "### 3.5 Calibration curves",
        "",
        "The curves bin σ into deciles, pooled over buses or within each bus, and compare the RMS σ of each decile "
        "with its RMSE.",
        "",
        "- **Pooled curves** mostly separate buses, because the White Noise level differs between buses.",
        "- **Within-bus curves** isolate the input dependence.",
        "",
        "ENCE is the mean |RMS σ − RMSE| / RMS σ over the bins (Levi et al. 2022).",
        "",
        _table(["day set", "curve", "model", "ENCE", "per-bus mean ENCE", "RMS σ top/bottom decile",
                "RMSE top/bottom decile", "RMSE/RMS σ range over bins"], curve_rows),
        "",
        f"- **Ranking improves.** On the test days, within buses, the realized RMSE ratio between the top and bottom "
        f"σ deciles is {cl_w['rmse_top_over_bottom_bin']:.2f} for L18 against {cb_w['rmse_top_over_bottom_bin']:.2f} "
        "for B.",
        f"- **The predicted contrast stays much smaller than the realized one** for both models: "
        f"{cl_w['rms_sigma_top_over_bottom_bin']:.2f} for L18 and {cb_w['rms_sigma_top_over_bottom_bin']:.2f} for B.",
        f"- **ENCE worsens.** On the test days the pooled ENCE goes from {cb_p['ence']:.4f} to {cl_p['ence']:.4f}, "
        f"the within-bus ENCE from {cb_w['ence']:.4f} to {cl_w['ence']:.4f} and the per-bus mean from "
        f"{cb_w['per_bus_mean_ence']:.4f} to {cl_w['per_bus_mean_ence']:.4f}. L18's worst within-bus decile has "
        f"RMSE/RMS σ = {cl_w['max_rmse_over_rms_sigma']:.2f}, against {cb_w['max_rmse_over_rms_sigma']:.2f} for B. "
        f"On the calibration days the per-bus mean ENCE is {cbc['per_bus_mean_ence']:.4f} for B and "
        f"{clc['per_bus_mean_ence']:.4f} for L18; the pooled and within-bus ENCE are worse for L18.",
        "",
        "![calibration curves](figures/calibration_curves.png)",
    ])


def _results_matched(r):
    rows = []
    for day_set, title in DAY_SETS.items():
        for stratum in ["overall"] + STRATA:
            row = [title, stratum.replace("inf", "∞")]
            for model in (MODEL_B, MODEL_L):
                m = r.matched(day_set, model, stratum)
                if m["n_pairs"] > 0:
                    row += [f"{int(m['n_pairs']):,}", _f(m["predicted_sigma_ratio"], 3),
                            _f(m["realized_rmse_ratio"], 3), _f(m["concordance"], 4), _f(m["log_r_over_log_s"], 2)]
                else:
                    row += ["0", "–", "–", "–", "–"]
            rows.append(row)
    sens = []
    for day_set, title in DAY_SETS.items():
        for model in (MODEL_B, MODEL_L):
            a = r.matched(day_set, model)
            c = r.matched(day_set, model, subset="cross_day_pairs")
            bm = a
            sens.append([title, model, _f(bm["bus_median_concordance"], 4), _f(bm["bus_median_predicted_sigma_ratio"], 4),
                         _f(bm["bus_median_realized_rmse_ratio"], 4), _f(c["concordance"], 4),
                         _f(c["log_r_over_log_s"], 2)])
    share = {(d, m): _high_share(r, d, m) for d in DAY_SETS for m in (MODEL_B, MODEL_L)}
    t = "test"
    sb, sl = r.matched(t, MODEL_B), r.matched(t, MODEL_L)
    hi_ratio = [float(r.matched(t, MODEL_L, s)["log_r_over_log_s"]) for s in HIGH_STRATA]
    top_conc = {m: float(r.matched(t, m, STRATA[-1])["concordance"]) for m in (MODEL_B, MODEL_L)}
    return "\n".join([
        "### 3.6 Matched predictions",
        "",
        "**Pairs.** For each bus, all pairs of predictions whose means differ by at most δ_i; each model pairs its own "
        "means. Within a pair, \"high\" is the member with the larger σ.",
        "",
        "**Quantities:**",
        "",
        "- s = √(Σσ_high²/Σσ_low²), the predicted increase of RMS uncertainty;",
        "- r = √(Σe_high²/Σe_low²), the realized increase of RMSE;",
        "- concordance P(|e_high| > |e_low|), with ties counted as ½;",
        "- log r / log s, where 1 means the predicted increase is realized in full.",
        "",
        "All buses, all pairs:",
        "",
        _table(["day set", "σ-ratio stratum", "B pairs", "B s", "B r", "B conc.", "B log r/log s", "L18 pairs", "L18 s",
                "L18 r", "L18 conc.", "L18 log r/log s"], rows),
        "",
        "Bus-median version and sensitivity to pairs from different days only:",
        "",
        _table(["day set", "model", "bus-median concordance", "bus-median s", "bus-median r",
                "cross-day concordance", "cross-day log r/log s"], sens),
        "",
        f"- **Bulk of the pairs.** Most pairs have nearly equal σ (σ ratio below 1.1). In that bulk neither model "
        f"ranks errors better than chance: overall concordance on the test days is {sb['concordance']:.4f} for B and "
        f"{sl['concordance']:.4f} for L18.",
        f"- **Strata with a σ ratio of 1.25 or more.** L18 places more pairs here: {_pct(share[(t, MODEL_L)])} of its "
        f"test pairs against {_pct(share[(t, MODEL_B)])} for B. There its predicted increases are close to the "
        f"realized ones (log r/log s {min(hi_ratio):.2f}–{max(hi_ratio):.2f}). Its concordance in the [2, ∞) "
        f"stratum is {top_conc[MODEL_L]:.2f}, against {top_conc[MODEL_B]:.2f} for B.",
        f"- **Overall ratio.** For all pairs it is {sl['log_r_over_log_s']:.2f} for L18 and "
        f"{sb['log_r_over_log_s']:.2f} for B. B's value is above 1 because its realized error increase exceeds its "
        f"very small predicted increase (s = {sb['predicted_sigma_ratio']:.3f}).",
        "- **Stability.** With log s that close to 0, the overall ratio is numerically unstable. That is why the "
        "strata are the more informative view.",
        "",
        "![matched pairs](figures/matched_pairs.png)",
    ])


def _results_days(r):
    b, lt = r.arrays("test")
    bus_order = [int(v) for v in b["bus_order"]]
    rows = []
    for key, day in r.frozen["representative_days"].items():
        idx = np.flatnonzero(b["day"] == day)
        for bkey, bus in r.frozen["representative_buses"].items():
            j = bus_order.index(int(bus))
            kind = "unmeasured" if bkey.startswith("unmeasured") else "measured"
            row = [f"{day} ({key.replace('_', ' ')})", f"{bus} ({kind})"]
            for arr in (b, lt):
                e = arr["y"][idx, j] - arr["mu"][idx, j]
                sd = np.sqrt(arr["var"][idx, j])
                row += [_f(np.sqrt(np.mean(e ** 2)) * S, 2), _f(np.sqrt(np.mean(sd ** 2)) * S, 2),
                        _f(sd.max() / sd.min(), 2), _f(stats.spearmanr(sd, np.abs(e)).statistic, 2)]
            rows.append(row)
    figs = [f"![test day {d}](figures/representative_day_{d}.png)" for d in r.frozen["representative_days"].values()]
    return "\n".join([
        "### 3.7 Representative days",
        "",
        "The test days with the lowest, median and highest daily mean of the summed noisy measured P, at buses 39, 29 "
        "and 40. These are B's unmeasured buses with the largest and smallest development RMSE and its measured bus "
        "with the largest. Per day and bus: the RMSE, the RMS σ, the max/min ratio of σ over the day, and the "
        "Spearman correlation of σ with |e| over the 96 timesteps.",
        "",
        _table(["day", "bus", "B RMSE", "B RMS σ", "B σ max/min", "B ρ(σ, abs e)", "L18 RMSE", "L18 RMS σ",
                "L18 σ max/min", "L18 ρ(σ, abs e)"], rows),
        "",
        "Within a day both σ curves are flat for most of the day and rise together at the same few timesteps. L18's "
        "excursions are larger.",
        "",
        "- **Where the large errors are.** They cluster in a few periods, for example around noon on day 37 and in "
        "the morning on day 12. There σ rises only to a fraction of |e|, for both models.",
        "- **Means.** The L18 mean follows the B mean closely and is visibly worse at some of these peaks.",
        "",
        *[f + "\n" for f in figs],
    ])


def _criteria_section(r, crit):
    rows = []
    for day_set, title in DAY_SETS.items():
        c = crit[day_set]
        rows.append([title, f"upper 95 % bound {100 * c['rmse']['ci95_high']:+.2f} % (margin +{100 * NON_INFERIORITY_RMSE:.0f} %): "
                     f"{_yes(c['a'])}",
                     "; ".join(f"{B_LABELS[k]}: {'entirely above 0' if v else 'not entirely above 0'}" for k, v in
                               c["b_parts"].items()) + f" → {_yes(c['b'])}",
                     f"Spearman {_ci(c['spearman'], 1, 4)}: {_yes(c['c1'])}; concordance "
                     f"{c['concordance'][MODEL_L]:.4f} vs {c['concordance'][MODEL_B]:.4f}: {_yes(c['c2'])}; "
                     f"log r/log s {c['ratio'][MODEL_L]:.2f} vs {c['ratio'][MODEL_B]:.2f}: {_yes(c['c3'])} → "
                     f"{_yes(c['c'])}",
                     "supported" if c["conclusion"] else "**not supported**"])
    ct = crit["test"]
    return "\n".join([
        "## 4. Pre-registered reading criteria",
        "",
        _table(["day set", "(a) accuracy not sacrificed", "(b) probabilistic quality not sacrificed",
                "(c) more informative uncertainty", "conclusion"], rows),
        "",
        "**Verdict on the primary set (61 test days, all buses):**",
        "",
        f"- **(a) and (b): {'met' if ct['a'] and ct['b'] else 'not met'}.** The RMSE increase is significant: its "
        "interval excludes 0 and exceeds the margin. NLPD, CRPS and |log RMS z| are significantly worse.",
        f"- **(c): {'met' if ct['c'] else 'not met'}.** Its first two parts are met: the Spearman gain is significant, and the "
        "concordance is higher, though only in the third decimal. The third part, \"log r/log s not lower than "
        "B's\", is not met as written.",
        "",
        "Post hoc, a caveat about that third part (it does not change the verdict):",
        "",
        "- The value 1 is the ideal. B's ratio lies above 1 and L18's lies closer to 1, so read as \"closer to 1\" the "
        "part would be met.",
        "- The protocol fixed the rule \"not lower\", and the rule is reported as fixed.",
        "- The conclusion fails on (a) and (b) whichever reading is used.",
    ])


def _discussion(r):
    hb, hl = r.hyper.loc[MODEL_B], r.hyper.loc[MODEL_L]
    vb, vl = r.var("test", MODEL_B), r.var("test", MODEL_L)
    lat_ratio = vl["mean_latent_variance"] / vb["mean_latent_variance"]
    return "\n".join([
        "## 5. Discussion",
        "",
        "**What the constraint does.** With ℓ fixed at the bound, the optimizer has two ways to accommodate the "
        "shorter correlation scale: inflate the White Noise or reshape the signal prior. It reshapes the signal "
        "prior.",
        "",
        f"- c falls from {hb['constant_value']:.2f} to {hl['constant_value']:.2f}, while the prior slope scale c/ℓ² "
        f"changes much less (×{(hl['constant_value'] / hl['length_scale'] ** 2) / (hb['constant_value'] / hb['length_scale'] ** 2):.2f}).",
        "- w_i falls by a few percent.",
        "- The resulting prior has more effective degrees of freedom. The posterior mean can bend at a smaller input "
        "distance, which the training LML penalizes.",
        "",
        "**What it does to the uncertainty.** The posterior latent variance at a new input grows when that input is "
        "farther from the training inputs on the scale ℓ. With ℓ halved, the same test input is effectively twice as "
        "far away.",
        "",
        f"- The mean latent variance therefore rises by a factor {lat_ratio:.2f} on the test days.",
        "- It also varies more between operating points that lie close to the training data and those that do not, "
        "which is the input dependence the experiment looked for.",
        f"- The lower w_i offsets the larger latent variance, so the mean σ² changes by only "
        f"{_pct(vl['mean_predictive_variance'] / vb['mean_predictive_variance'] - 1, 1, True)}.",
        "- The input-dependent part is still a small share of σ², so σ remains nearly constant over time.",
        "",
        "**Why that is not enough.** The large errors of this estimator occur at a few timesteps (section 3.7). They "
        "are much larger than any σ either model predicts there.",
        "",
        "- A stationary RBF kernel with a single length scale has only one mechanism for larger σ: distance from the "
        "training inputs.",
        "- By the kernel's own measure of distance, the latent variance, these timesteps are not much farther from "
        "the training inputs than ordinary ones. σ therefore cannot react to them in proportion.",
        "- Shortening ℓ amplifies the distance signal that exists. It does not create one that tracks the error, and "
        "it costs mean accuracy because the posterior mean becomes less smooth than the data support.",
        "",
        "**Bottom line.** In this setting the unconstrained LML optimum (ℓ ≈ 37) is not an artefact that hides useful "
        "input-dependent uncertainty. Moving away from it trades accuracy for a small, partly informative increase "
        "in σ variability, and the probabilistic scores get worse. Input-dependent uncertainty that tracks the error "
        "would need a model of where the residual variance comes from, rather than a shorter length scale of the "
        "same stationary kernel. This experiment does not test any such model.",
    ])


def _limitations(r):
    return "\n".join([
        "## 6. Limitations and deviations",
        "",
        "- **Exploratory.** One bound value, one season, one network, one training set of 15 days and a single "
        "optimizer start. Because the bound is active, the result describes ℓ = 18 only; it says nothing about "
        "values between 18 and 37.",
        "- **Anticipated calibration-day results.** Before the protocol, an exploratory profile-likelihood script "
        "evaluated ℓ = 18 on the calibration days (disclosed in the protocol). This experiment's calibration-day RMSE "
        "increase agrees with that analysis. The test days had been examined before for Model B in earlier "
        "experiments, but no constrained model had been evaluated on them.",
        "- **Order of work.** The metric code was committed before the evaluation was run. The evaluation stage was "
        "first run without the presentation step. The figure and report code was then written after the metrics had "
        "been seen. It reads only the exported files and changes no metric, but the choice of figures, their layout "
        "and the wording of this report were made with the results known.",
        "- **Criterion (c), third part.** As discussed in section 4, \"not lower than B's\" was a poorly chosen "
        "direction for a ratio whose ideal is 1. It is reported as written.",
        "- **LML decomposition.** With free c and w_i, the data-fit term is fixed at −nT/2 at any interior optimum "
        "(section 2). The decomposition the protocol asked for therefore does not separate fit from complexity. It "
        "is reported in full, and the interpretation relies on the spectrum and the effective degrees of freedom "
        "instead.",
        "- **Uncertainty of the estimates.**",
        "  - The bootstrap resamples whole days, which keeps the within-day dependence, but 15 calibration days give "
        "wide intervals.",
        "  - The matched-pair statistics and calibration-curve summaries have no intervals, because the protocol did "
        "not require them.",
        "  - The strata with a σ ratio of 2 or more hold few pairs, especially for B.",
        "- **Figures added beyond the protocol:** training diagnostics, variance components, reliability and the "
        "bootstrap forest plot. They are descriptive and change no criterion.",
    ])


def _files(r):
    rt = r.runtime
    train, ev = rt["train"], rt["evaluate"]
    return "\n".join([
        "## 7. Files and reproduction",
        "",
        "All paths are relative to `results/lengthscale_upper_bound_18/winter/`:",
        "",
        "- `checkpoints/voltage_gp1_15days_ls18_{shared,per_output}.pth`: the L18 checkpoints.",
        "- `inputs/`:",
        "  - B's copied checkpoints;",
        "  - B's extracted calibration-day and test-day predictions (`model_b_*.npz`);",
        "  - the source frozen record, provenance and the test-day load statistic.",
        "- `models/`: hyperparameters, per-bus training diagnostics, the shared stage and the optimizer trace.",
        "- `frozen_record.json`: the training-stage record written before evaluation (protocol hash, checkpoint "
        "hashes, diagnostics).",
        "- `predictions/l18_{calibration,test}.npz`: y, mean, predictive and latent variance, and w_i in p.u.².",
        "- `metrics/{calibration,test}_days/*.csv`: all evaluation tables.",
        "- `metrics/runtime.json`: runtimes.",
        "- `validation/`: the consistency checks.",
        "- `figures/*.png`: the figures shown above.",
        "- `manifest.json`: the file list, versions and git state.",
        "",
        f"Runtime on a {rt.get('hardware_note', 'CPU')}:",
        "",
        f"- shared-noise fit {train['shared_fit_seconds']:.1f} s;",
        f"- per-output fit {train['per_output_fit_seconds']:.1f} s;",
        f"- L18 prediction {ev['l18_prediction_calibration_seconds'] + ev['l18_prediction_test_seconds']:.2f} s for "
        "both day sets;",
        f"- the evaluation stage {rt['evaluate_stage_total']:.0f} s in total, mostly the matched-pair analysis.",
        "",
        "Reproduction, from the repository root, with the project environment:",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage train",
        "PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage evaluate",
        "PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage report",
        "PYTHONPATH=src python -m pytest tests/test_lengthscale_bound.py",
        "```",
        "",
        "`--stage train` overwrites the L18 checkpoints and the frozen record. `--stage report` rebuilds only the "
        "figures and this report.",
    ])


REFERENCES = "\n".join([
    "## References",
    "",
    "- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. "
    "*Journal of the American Statistical Association*, 102(477), 359–378.",
    "- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of "
    "Statistics*, 17(3), 1217–1241.",
    "- Levi, D., Gispan, L., Giladi, N., & Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in "
    "regression tasks. *Sensors*, 22(15), 5540.",
    "- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. "
    "§5.4.1 (marginal likelihood and Occam's razor), §9.4 (derivative observations).",
])


def write_report(out):
    r = Results(out)
    summary, crit = _summary(r)
    hl = r.hyper.loc[MODEL_L]
    head = "\n".join([
        "# Constrained RBF length scale (ℓ ≤ 18): winter |V| GPR",
        "",
        "**Branch:** `experiment/lengthscale-upper-bound-18`, based on `4cc273c`.",
        "",
        "**Baseline:** the unconstrained 15-day Gaussian GPR, Model B of `experiment/two-stage-residual-gp` (ℓ ≈ "
        f"{r.hyper.loc[MODEL_B, 'length_scale']:.2f}), reused without retraining.",
        "",
        f"**The single change:** `length_scale_bounds = (1e-2, 18.0)` in both optimization stages; final ℓ = "
        f"{hl['length_scale']:.3f}.",
        "",
        "**Status:** exploratory sensitivity experiment. It does not try to establish 18 as an optimal value.",
        "",
        "**Protocol:** [PROTOCOL.md](../PROTOCOL.md), committed before training and evaluation. Its SHA-256 is checked "
        "by the evaluation stage.",
    ])
    sections = [head, summary, _setup(r), _training(r), _results_scores(r), _results_variance(r), _results_bus_daily(r),
                _results_temporal(r), _results_matched(r), _results_days(r), _criteria_section(r, crit), _discussion(r),
                _limitations(r), _files(r), REFERENCES]
    path = out / "REPORT.md"
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path
