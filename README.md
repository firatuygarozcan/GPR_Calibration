# GPR_Calibration: uncertainty calibration and residual covariance for PhI-GPR

A post-processing layer for the PhI-GPR distribution-system state estimator
(SimBench LV network `1-LV-semiurb4--2-sw`, noisy P/Q/|V| at 30 % of the buses,
|V| and θ_rel estimated at all 43 non-reference buses). The GP itself is the
PhI-GPR per-bus-noise GPyTorch model, reproduced unchanged; on top of it this
repository learns

1. a Gaussian variance scaling `σ_cal = a_i σ` (global vs. regularized per bus), and
2. a cross-bus residual correlation `C` (one 43 × 43 matrix each for |V| and θ),
   giving the joint predictive covariance `Σ_t = D_t C D_t`, `D_t = diag(σ_cal)`,

from five held-out calibration days. Means are never changed. This pilot runs
**winter only**; the layout is ready for the other seasons.

PhI-GPR (`firatuygarozcan/PhI-GPR`, branch `audit/physical-consistency-steps-1-2`,
commit `d8f7825`) was used read only. See [PROVENANCE.md](PROVENANCE.md).

## Experiment

| Step | What happens |
|---|---|
| Ground truth | Clean SimBench AC power flow (pandapower `run_timeseries`, same settings as PhI-GPR) for the 8 736 winter timesteps only, cached per season. Matches the PhI-GPR full-year truth to 2.3e-12 p.u. / 8.9e-11°. |
| Split | The original 30 winter training days and 61 test days are unchanged. 5 of the 30 are held out for calibration (block-centre rule: 7 Jan, 26 Jan, 13 Feb, 3 Dec, 22 Dec); the GP is trained on the remaining 25. |
| Model | Shared-kernel GPyTorch GP, then the per-output-noise GP (shared `c`, `ℓ`; one `w_i` per bus) warm-started from it, for |V| and θ separately. Bus-mean and ridge reference predictors on the same rows. |
| Calibration | Global factor (Gaussian MLE) vs. per-bus factors shrunk towards it (empirical Bayes; day-jackknife sampling variance). Selection by leave-one-calibration-day-out NLPD with a one-SE rule. |
| Covariance | Ledoit–Wolf shrinkage of the calibrated standardized residual correlation, intensity floored by leave-one-day-out CV, eigenvalue floor, unit diagonal. |
| Evaluation | Bus-wise, daily and pooled MAE, RMSE, 50/90/95 % coverage, interval width, z statistics, NLPD, CRPS (scopes `unmeasured_only`, `all_predicted_buses`); joint NLPD, energy score, variogram score and Mahalanobis/χ² diagnostics for raw-independent, calibrated-independent and calibrated-joint models; Δ|V| and Δθ along the 42 lines. |
| Physical consistency | PhI-GPR steps 1–3 (44-bus state, `S = V conj(Ybus V)`, nodal mismatch) and line loading for the mean state; Monte Carlo propagation of the predictive uncertainty to P, Q and line currents. |
| Reproduction | The per-bus-noise GP refitted on the original 30 days reproduces the PhI-GPR winter test predictions to 1.6e-12 p.u. / 8.8e-11°. |

Details: [docs/methodology.md](docs/methodology.md).

## Winter results (test days)

Full tables: [results/winter/REPORT.md](results/winter/REPORT.md). Format:
[results/README.md](results/README.md).

| | \|V\| | θ_rel |
|---|---|---|
| Global factor `a` (± day-jackknife SE) | 1.002 ± 0.054 | 1.033 ± 0.082 |
| Per-bus shrinkage weight / selected | 0 / global | 0 / global |
| 95 % coverage, unmeasured buses: raw → calibrated | 93.60 % → 93.63 % | 93.95 % → 94.74 % |
| RMS of z, unmeasured buses: raw → calibrated | 1.094 → 1.092 | 1.031 → 0.998 |
| Joint NLPD (43 buses): independent → joint `C` | −278.5 → −384.5 | −85.0 → −196.2 |
| Variogram score (p = 0.5): independent → joint | 0.0292 → 0.0128 | 8.14 → 0.63 |
| Energy score: independent → joint | 1.71e-3 → 1.61e-3 | 0.141 → 0.125 |
| Joint χ² 95 % region coverage: independent → joint | 76.3 % → 93.7 % | 79.2 % → 99.7 % |
| CRPS of differences along lines: independent → joint | 1.18e-4 → 2.11e-5 p.u. | 1.12e-2 → 1.19e-3 ° |

What this shows:

* The per-bus-noise GP is already close to marginally calibrated. Five days
  cannot resolve a correction of a few percent: the global factors are within
  one jackknife SE of 1, the per-bus spread is fully explained by day-to-day
  sampling noise (shrinkage weight 0), and in leave-one-day-out CV the raw σ
  scores as well as or slightly better than either scaling. Applying the
  global factor to the test days moves θ coverage from 93.9 % to 94.7 % and
  leaves |V| unchanged. |V| stays slightly overconfident on the test days
  (RMS z 1.09), driven by a few test days with RMS z up to 1.75 that the
  calibration days do not contain.
* The residuals are strongly correlated across buses (median off-diagonal
  correlation 0.89 for |V|, 0.985 for θ). Treating buses as independent
  distorts every derived quantity: the 95 % intervals of Δ|V|, Δθ, nodal
  injections and line currents are 8.5–11 times wider than under the joint
  model (and still miss line currents, whose sampled magnitudes are biased
  upwards). The joint covariance improves the joint NLPD by more than 100 nats
  per timestep and the CRPS of the line differences about 6× (Δ|V|) and 9× (Δθ).
* With the Ledoit–Wolf intensity (δ ≈ 0.01) the joint model is conservative in
  the near-null directions of `C` (mean Mahalanobis² 17 for |V| and 5.5 for θ,
  expected 43; line-difference RMS z 0.53 / 0.21). A post-hoc sensitivity table
  shows the trade-off with smaller δ (sharper, better log score, lower χ²
  coverage); it was not used for any choice.
* The mean state, and therefore the PhI-GPR physical-consistency results
  (nodal mismatch, line loading), is identical for raw and calibrated
  uncertainty; only the propagated intervals change.

## Installation

Python 3.12, CPU only.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

The pins are those of PhI-GPR (`torch 2.15.0`, `gpytorch 1.15.2`,
`pandapower 3.1.2`, `simbench 1.6.1`, `numpy 2.2.6`, `scikit-learn 1.8.0`, ...)
without the dashboard packages.

## Running

```bash
.venv/bin/python scripts/run_experiment.py --season winter
```

Runs everything for one season (about 4 minutes on an Apple M3) and writes
`results/winter/`. Caches and model checkpoints go to `outputs/` (git-ignored).
To include the reproduction check, point `--reference-results` to the
`results/` folder of a read-only PhI-GPR checkout at commit `d8f7825`:

```bash
.venv/bin/python scripts/run_experiment.py --season winter --reference-results ../PhI-GPR/results
```

## Tests

```bash
.venv/bin/python -m pytest
```

Covers the ported GP (tied-noise equivalence, fast vs. reference path, analytic
gradient, checkpoints), the split, the scores (against scipy and Monte Carlo),
calibration, covariance validity and bus order, the physics port against
pandapower, and the integrity of the exported results (no calibration or
training day in the test predictions, `std_cal = a · std_raw`, valid ordered
correlation matrices).

## Adding a season

All four seasons are defined in `config.SEASON_DAY_RANGES`. Add the season to
`config.ENABLED_SEASONS` (or pass `--season spring`); its ground truth is
computed for its own timesteps only, and its results go to `results/<season>/`
with the same layout. Nothing of an existing season is recomputed.

## Repository layout

```
src/gpr_calibration/   config, network, timeline/split, ground truth, dataset,
                       models/ (ported GPs), baselines, calibration, covariance,
                       scoring, evaluation, physics, pipeline, reproduction,
                       report, figures
scripts/               run_experiment.py
tests/                 pytest suite
results/<season>/      exported results, REPORT.md, figures
docs/                  methodology
```

## Limitations

* Five calibration days: the scaling factors carry ±5–8 % uncertainty and do
  not cover all operating conditions of the test days.
* `C` is constant over time; it is estimated from 480 strongly autocorrelated
  timesteps. |V|–θ cross-correlation is not modelled (two 43 × 43 matrices, no
  86 × 86 model).
* The block-centre calendar rule gives three weekdays and two Saturdays, no
  Sunday.
* Line currents propagated from sampled voltages are biased upwards (magnitude
  of a noisy phasor), which lowers their interval coverage.

## Heteroscedasticity experiment (winter, |V|)

A separate, self-contained experiment on the branch
`experiment/winter-heteroscedasticity` asks whether an input-dependent residual
variance `w_i(x)` improves the probabilistic |V| predictions. It does not use
the calibration or covariance layers above, and it does not change any of
their code or results.

* The split is the same as above: 25 GP days, 5 variance-model days and 61 test days.
* The inputs of the four zero-injection buses are replaced by exact zeros for
  every configuration (A0 = original inputs, for comparison only).
* A = homoscedastic GP. B = the same GP, with `w_i` replaced by an anchored
  multiplicative variance model. C = a constant refit control. A, B and C share
  the same mean and latent variance.
* Result: B improves NLPD by 0.023 and CRPS by 0.40 % over A, with
  day-bootstrap intervals that exclude 0, at a +0.6 % mean interval width.
  C does not improve on A. B fails under reverse power flow, which is almost
  absent from the 5 variance-model days.

Report: [docs/heteroscedasticity_report.md](docs/heteroscedasticity_report.md).
Results, figures, the generated `REPORT.md` and the interactive
`dashboard.html` (self-contained, open it in a browser) are in
`results/heteroscedastic/winter/`. Code is in `src/gpr_calibration/heteroscedastic/`.

```bash
.venv/bin/python scripts/run_heteroscedastic_experiment.py --season winter
```

```bash
.venv/bin/python -m pytest tests/test_heteroscedastic.py
```

## Four-season heteroscedasticity experiment (corrected protocol, |V|)

The branch `experiment/seasonal-heteroscedasticity` re-does the heteroscedasticity experiment for all
four seasons under a corrected protocol. The original winter experiment had looked at test-day statistics
before its selection code was written, and its penalty rule depended on the grid's upper bound
([docs/heteroscedasticity_protocol_deviation.md](docs/heteroscedasticity_protocol_deviation.md)).

* **Protocol fixed before any development run**
  ([docs/seasonal_heteroscedasticity_protocol.md](docs/seasonal_heteroscedasticity_protocol.md)):
  * the six original candidate features with all 63 subsets;
  * penalties at their CV minimum, chosen by a simulation study;
  * one-SE parsimony over model classes;
  * a pre-registered evaluation plan.
* **Strict separation.** Per season: 25 GP days, 5 variance-model days and the remaining test days.
  * Development code cannot request a test day.
  * Test data unlock only after `verify_freeze` confirms the committed freeze record.
  * The four models were frozen and pushed (`FREEZE.json`, commit `c6f4a9a`) before the single evaluation.
* **Configurations per season.** A = homoscedastic GP with the zero-injection treatment; B = the selected
  input-dependent w_i(x), which replaces w_i; C = constant refit; D1 = CV-best class; D2 = B at A's mean
  width. Means and latent variances are identical across configurations.
* **Result (B − A NLPD, HAC SE).**

  | season | B − A NLPD (HAC SE) | status |
  |---|---|---|
  | winter | −0.023 (0.007) | re-analysis of **previously inspected** test days |
  | spring | −0.035 (0.008) | untouched |
  | summer | −0.031 (0.005) | untouched |
  | autumn | −0.022 (0.007) | untouched |

  All four are Holm-significant. The gain comes mainly from redistributing width (D2), not from the level
  (C is worse than A).
* **Weaknesses** reported as limitations:
  * B over-widens its widest intervals;
  * it loses on medium-load steps;
  * winter still fails under reverse flow, but the untouched seasons do not.
* **Winter.** The corrected protocol re-selects the original winter model. That does not repair the
  original violation.

Report: [docs/seasonal_heteroscedasticity_report.md](docs/seasonal_heteroscedasticity_report.md).

Where the outputs are, in `results/heteroscedastic_seasonal/`:
* results: `<season>/development/`, `<season>/evaluation/` and `overall/`;
* generated tables: `REPORT.md`;
* figures: `figures/`;
* interactive dashboard: `dashboard/index.html`. It needs the `data/` folder beside it and has no external
  requests.

Code is in `src/gpr_calibration/heteroscedastic/seasonal/`. The original winter experiment and its
dashboard are unchanged.

```bash
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py develop --season all
```

```bash
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py freeze
```

```bash
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py evaluate
```

```bash
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py present
```

```bash
.venv/bin/python -m pytest tests/test_seasonal_isolation.py tests/test_seasonal_models.py
```
