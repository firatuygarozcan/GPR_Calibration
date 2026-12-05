# Results format

One folder per season (`results/<season>/`), identical layout for every season.
Only winter has been run. `REPORT.md` in each folder summarizes the tables and is
generated from them.

| Path | Content |
|---|---|
| `manifest.json` | provenance (source commit, git state, package versions), split with calibration-day rule and noise seeds, bus order (GP output order = row/column order of the correlation matrices), measured/reference buses, ground-truth summary, angle reference, model fits, calibration and covariance summaries, reproduction summary, file list |
| `REPORT.md` | human-readable summary |
| `split/days.csv` | every season day: date, weekday, portion (`jan_feb` / `december`), role (`train` / `calibration` / `test`), original PhI-GPR role, number of timesteps, load/voltage statistics and percentile ranks within the original training days |
| `models/hyperparameters.csv` | one row per GP (`c`, `ℓ`, median/min/max `w_i`, log ML, optimizer result, warm start) |
| `models/per_output_noise.csv` | learned `w_i` per bus and target (normalized and physical) |
| `models/optimization_log.csv` | L-BFGS-B trace of every per-output fit |
| `models/baseline_parameters.csv` | bus-mean and ridge reference predictors |
| `predictions/test_predictions.parquet` | one row per test timestep × bus × quantity (see below) |
| `predictions/calibration_predictions.parquet` | the same for the calibration days |
| `predictions/baseline_test_predictions.parquet` | reference predictors on the test days (`std_raw` only) |
| `calibration/scaling_factors.csv` | per target and bus: `z` mean and RMS, unshrunk, global, per-bus and selected factor, selected model |
| `calibration/scaling_cross_validation.csv` | leave-one-calibration-day-out NLPD/CRPS of raw, global and per-bus scaling |
| `calibration/calibration_summary.json` | global factor with day-jackknife SE, shrinkage weight and variance components, selection |
| `covariance/correlation_<quantity>.csv` | regularized 43 × 43 correlation `C` used in `Σ_t = D_t C D_t` (labels `bus|SimBench name`) |
| `covariance/sample_correlation_<quantity>.csv` | unregularized second-moment correlation `R` of the calibration residuals |
| `covariance/covariance_summary.json` | `δ` (Ledoit–Wolf, CV, used), eigenvalues, condition number, off-diagonal statistics |
| `covariance/shrinkage_cross_validation.csv` | leave-one-day-out joint log score per `δ` (calibration days) |
| `covariance/shrinkage_sensitivity_test_post_hoc.csv` | post-hoc test-day sensitivity of joint and line-difference scores to `δ`; not used for any choice |
| `metrics/metrics.csv` | long table: dataset × model × uncertainty × scope × quantity × metric |
| `metrics/pooled_metrics.csv` | the same in wide form |
| `metrics/bus_metrics.csv`, `daily_metrics.csv`, `daily_bus_metrics.csv` | bus-wise, daily and daily × bus marginal metrics |
| `metrics/joint_metrics.csv`, `joint_daily_metrics.csv` | joint NLPD, energy and variogram scores, Mahalanobis / χ² diagnostics |
| `metrics/joint_timestep_scores.parquet` | the joint scores per timestep |
| `metrics/line_difference_pooled.csv`, `line_difference_metrics.csv` | Δ|V| and Δθ along lines under each uncertainty model |
| `physical_consistency/nodal_mismatch.parquet` | step 1–3 nodal P/Q of the GP mean state and its mismatch (MW, Mvar) |
| `physical_consistency/line_loading.parquet` | line current and loading from the GP mean state vs. truth |
| `physical_consistency/line_mapping.csv` | line → ppc branch row, ratings |
| `physical_consistency/uncertainty_propagation.csv`, `_summary.csv` | Monte Carlo coverage, width and CRPS of P, Q and line current |
| `physical_consistency/physical_consistency_summary.json` | ground-truth checks and summaries |
| `reproduction/` | comparison of the 30-day refit with the PhI-GPR exports |
| `figures/` | diagnostic PNGs |

## `predictions/*.parquet`

| Column | Meaning |
|---|---|
| `season`, `dataset` | season; `calibration` or `test` |
| `model` | `gp` (or the baseline name) |
| `timestamp`, `simbench_step`, `date`, `day_of_year`, `step_in_day` | original SimBench timeline keys (as PhI-GPR) |
| `bus`, `bus_name`, `measured_flag` | pandapower index, exact SimBench name, sensor flag |
| `quantity` | `vm_pu` (p.u.) or `va_rel_degree` (degree, `va_degree − θ_offset`, `θ_offset = −150°`) |
| `y_true` | clean AC power-flow truth |
| `mean` | GP predictive mean (never modified by calibration) |
| `std_raw` | raw GP predictive std (latent + learned `w_i`) |
| `std_cal_global`, `std_cal_per_bus` | std scaled by the global / per-bus factor |
| `calibration_model`, `a_cal`, `std_cal` | selected model, its factor and the calibrated std (`a_cal · std_raw`) |
| `z_raw`, `z_cal` | standardized residuals with raw / calibrated std |

The joint predictive covariance of one timestep and quantity is
`Σ_t = diag(std_cal) · C · diag(std_cal)` with `C` from `covariance/` and the
buses in `manifest.json → bus_order`.

## Heteroscedasticity experiment

`results/heteroscedastic/<season>/` holds the separate heteroscedasticity
experiment (|V| only). It has its own layout, documented in its `REPORT.md`
(section *Files*) and in `docs/heteroscedasticity_report.md`. It does not read
or change the calibration and covariance results in `results/<season>/`.

## Four-season heteroscedasticity experiment (corrected protocol)

`results/heteroscedastic_seasonal/` holds the corrected four-season experiment (|V| only;
`docs/seasonal_heteroscedasticity_report.md`). It does not read or change any other results folder.

| Path | Content |
|---|---|
| `protocol/` | penalty-rule simulation study and the development-only audit of the original winter selection (`winter_deviation_audit.json`) |
| `<season>/development/` | development-day outputs only: `frozen_models.json` (GP record, learned parameters of B, C, D1, feature transforms, stratum thresholds, hashes), selection tables (`selection/`), variance-model-day predictions and features, ZI check |
| `FREEZE.json` | freeze record: SHA-256 of the four frozen model files, of the protocol and of the model/selection code |
| `<season>/evaluation/` | single test evaluation: pooled, daily, bus-wise and per-condition metrics; daily contrasts with HAC tests and block-bootstrap CIs; reliability, PIT, error-vs-σ, variance components, multipliers, input-dependence check; `operating_conditions.parquet` (true load, PV, transformer flow, both reverse-flow definitions, strata); `test_predictions.parquet` (`y_true`, `mean`, `v_lat`, `w_A` … `w_D2` per step and bus); `summary.json` |
| `overall/` | primary endpoint with Holm adjustment, pooled analyses, all contrasts, cross-season model table, original-vs-corrected winter comparison, `evaluation_manifest.json` |
| `REPORT.md`, `figures/`, `dashboard/` | generated tables, figures and the interactive four-season dashboard |

Winter test days were inspected in the original winter experiment; every winter evaluation output is a
re-analysis.
