# Provenance

This repository reproduces the per-bus-noise GPyTorch experiment of PhI-GPR for
one season and adds an uncertainty-calibration and residual-covariance layer.

| Item | Value |
|---|---|
| Source repository | `https://github.com/firatuygarozcan/PhI-GPR` |
| Source branch | `audit/physical-consistency-steps-1-2` |
| Source commit | `d8f78257ed6aba9ce2340cf105040f9c32ebf33e` |
| Access mode | Read-only clone in a separate directory; its push URL was disabled locally. Nothing was edited, committed, pushed, branched or merged in PhI-GPR, and no PhI-GPR output or checkpoint was written. |
| Reproduction inputs read | `results/phi_v_busnoise/`, `results/phi_theta_busnoise/` (manifest, predictions, hyperparameters, per-output noise, metrics), read only |

## Source files and how they were used

SHA-256 values are those of the files in the PhI-GPR working tree at the source
commit (the originals use CRLF line endings; the copies here use LF).

| PhI-GPR file | SHA-256 | Here | Relationship |
|---|---|---|---|
| `seasonal/gpytorch_models.py` | `1d2c73f1ff14a2f99221cb45cdb3988748aeaa8d8fb85e8c4858d73aecf66d51` | `src/gpr_calibration/models/shared_kernel.py` | verbatim; only `from config import GPR_ALPHA` became a relative import |
| `seasonal/per_output_noise.py` | `04ff09cacd8d37cdf56922bdd2c7ca68b1d2a557d2bc71ead1b9c79f6eb3a55c` | `src/gpr_calibration/models/per_output_noise.py` | verbatim; only the two import lines became relative imports |
| `seasonal/baselines.py` | `fbec72ddff6b613d621ef9ff3943e3c3d99060838ad4fb54ccff96f5dd2fec80` | `src/gpr_calibration/baselines.py` | verbatim |
| `seasonal/config.py` | `005794178dc2d2b52e4d90bc0d92bc530a9ff620ed13503e6105a9754f9187d6` | `src/gpr_calibration/config.py` | every value copied unchanged; calibration block and `ENABLED_SEASONS` added; backend switches removed |
| `seasonal/dsse.py` | `9fdb96a6dc80f385d6c75efc0ba16b3cc3bac5f24cedf166a7744c5981b75371` | `network.py`, `timeline.py`, `dataset.py`, `ground_truth.py` | bus identity, sensor placement, timeline, seasonal split, day-seeded noise, dataset construction and angle reference ported with unchanged bodies. Ground truth: same SimBench/pandapower procedure, restricted to the season's timesteps, cached per season, additionally logging `res_line` |
| `seasonal/seasonal_evaluation.py` | `7f8a269b9129c1f9c9425899c80ec0fe2ecedfba3ca40cc5f4ad21e1eb63d992` | `pipeline.py`, `evaluation.py` | season loop, per-output fit with shared warm start, 7-day prediction batches, scopes and metrics |
| `seasonal/quantities.py` | `c844813bfc854522d4b258f25e48a7ec30ff19370a48a81e944f44caed3f9069` | `dataset.py` | target column names `bus_<i>_vm_pu`, `bus_<i>_va_rel_degree` |
| `seasonal/results_export.py` | `35df29555bbad8e4c0496ce645afeea6712b15f8d0def63171004665e0f31dc6` | `pipeline.long_prediction_frame`, `provenance.py` | long prediction format kept and extended (`std_raw`, `std_cal`, ...) |
| `seasonal/physics_check.py` | `f1e19812552050234fded8198646c7a596521df2a556b405ed739453f9bd840a` | `physics.YbusModel` | same Ybus, ordering and sign convention; batched dense product instead of a sparse loop (same result, tested against `runpp`) |
| `seasonal/prepare_physics_inputs.py` | `022aa08c25d354bde006f1e263066da21eb355f8959c6310373e9c7614204310` | `physics.mean_state_consistency` | step 1 (44-bus state: reference set point, angle offset re-added) |
| `seasonal/compute_physical_injections.py` | `18e6fe526d061f4e27aef09360ae49d8447373c49003efbd88a0b5ff053a27ac` | `physics.mean_state_consistency` | step 2 (`S = V conj(Ybus V)`, injection convention) |
| `seasonal/evaluate_physical_mismatch.py` | `e918a16537cfcfd109809e0c80373e6e8e4e821f01e5331e870eccd5b865ec9d` | `physics.nodal_mismatch`, `physics.ground_truth_ybus_check` | step 3 (`delta = calc - (-res_bus)`, ground-truth tolerance 1e-6, consumption-sign negative control) |
| `seasonal/line_loading.py` | `10c160772e41d018ac44081714640cf0e6ab3ea7c6037a6d48bebf717e7603a7` | `physics.LineLoadingModel`, `physics.line_loading_check` | same `Y_f V`/`Y_t V` current formula, ratings and tolerances (1e-9 kA, 1e-6 pp) |
| `tests/test_per_output_noise.py` | `e4febb2954e29aabbf2569836e65d5dc270b76983a43a762602d746235372614` | `tests/test_per_output_noise.py` | tied-noise, fast-vs-reference path and gradient tests ported |

## Deliberately not carried over

* The scikit-learn GPR backend (`dsse.DSSEGaussianProcess`, `dsse.build_kernel`,
  the backend factory), `export_reference_sklearn.py`, `gpytorch_equivalence.py`
  and the `reference_sklearn` / `v_equivalence` results. scikit-learn is still
  used for `StandardScaler` (GP input scaling, unchanged), `RidgeCV`/`GroupKFold`
  (ridge baseline) and `LedoitWolf` (new covariance layer).
* The shared-noise result variants as an evaluated model. The shared-kernel GP
  itself is kept because the per-output-noise model is warm-started from it
  (unchanged PhI-GPR procedure).
* Kernel diagnostics (`kernel_diagnostics.py`), the Streamlit dashboard and its
  views, stress analysis, angle audit scripts, noise-model comparison and the
  model-identity checks.
* The full-year ground-truth run. Only the timesteps of an enabled season are
  computed. For winter (8 736 steps in two blocks, 1 Jan–29 Feb and 1–31 Dec)
  the result matches the PhI-GPR full-year exports to 2.3e-12 p.u. and 8.9e-11°
  (`results/winter/reproduction/`).

## Reproduction result (winter)

Refitting the per-output-noise GP on the original 30 training days reproduces
the PhI-GPR winter test predictions to 1.6e-12 p.u. (|V| mean), 8.8e-11° (θ
mean) and 4e-10 relative (std); every original winter metric agrees to 7e-12.
