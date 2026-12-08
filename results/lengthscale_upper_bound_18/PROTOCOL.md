# Protocol: RBF length scale with an upper bound of 18

Pre-registration. Committed before the constrained GP is trained and before any
evaluation of it. Its SHA-256 is stored in the frozen record and checked by the
evaluation stage.

**Status: exploratory sensitivity experiment.** It does not try to establish 18
as an optimal length scale.

- **Origin of the value 18.** It was proposed as a value between the
  unconstrained Model B (ℓ ≈ 36.98) and GP2 of `experiment/two-stage-residual-gp`
  (ℓ ≈ 2.07). It was not chosen by optimizing any score.
- **Test days.** The 61 winter test days were examined before, including
  Model B's results in `experiment/two-stage-residual-gp` and
  `experiment/student-t-posthoc`. No constrained model has been evaluated on
  them.
- **Calibration days.** Before this protocol, an exploratory analysis used a
  separate script on development data only (GP1 days and the 15 calibration
  days):
  - it computed the profile log marginal likelihood at fixed ℓ values,
    including ℓ = 18, with c and w_i re-optimized from a different start;
  - it scored those fits on the 15 calibration days.
  At ℓ = 18 it found:
  - a training LML about 563 nats below the unconstrained optimum;
  - an RMSE about 4.6 % higher on the calibration days;
  - a worse NLPD.
  If the bound is active, the calibration-day results of this experiment are
  therefore partly anticipated.

## 1. Question

Does restricting the RBF length scale to ℓ ≤ 18 have these effects?

1. It makes the GPR's predictive uncertainty more input-dependent: the
   uncertainty varies with the operating condition and tracks the realized
   error.
2. It does not sacrifice point accuracy.
3. It does not sacrifice probabilistic calibration.

The experiment also examines how the signal variance c and the per-bus White
Noise w_i adapt to the smaller length scale. It does not assume that a smaller
length scale improves the uncertainty.

## 2. Fixed configuration (identical to Model B)

- **Source.** Model B (`GP1`) of `experiment/two-stage-residual-gp`, commit
  `57963f4`.
- **Target.** Winter |V| at all 43 non-reference buses.
- **Split.**

  | set | days |
  |---|---|
  | training (15) | 4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366 |
  | calibration (15, held out) | 1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363 |
  | test (61) | the original 61 winter test days |

- **Inputs.** Identical input features, sensor placement (13 measured buses) and
  measurement-noise realizations:
  - training seed for the training and calibration days;
  - test seed for the test days.
- **Zero injection.** P/Q at buses 2, 15, 18 and 38 are known exact zeros, using
  the verbatim `zero_injection.py` of `e902c52`.
- **Normalization.**
  - `StandardScaler` on the training rows;
  - per-output mean and population SD of the training targets.
- **Kernel.** `c · RBF(ℓ)`, isotropic, shared by all outputs, plus a learned
  White Noise w_i per bus and training jitter α = 1e-10.
- **Training procedure.** The repository's `pipeline.fit_gp`:
  1. the shared-noise GP is optimized by L-BFGS-B on the LML from
     c = 1, ℓ = 1, w = 1e-3, with a single start;
  2. the per-output-noise GP is warm-started from the shared optimum (c, ℓ, and
     w for every w_i) and optimized over all 45 parameters.
- **Reused modules.** The two-stage modules `config`, `data`, `models`,
  `evaluation` and `zero_injection` are checked out unchanged from `57963f4`.

## 3. The single change

```
KernelSpec(length_scale_bounds=(1e-2, 18.0))      # repository default: (1e-2, 1e3)
```

- It is used for both the shared-noise and the per-output-noise optimization.
- Everything else keeps the repository defaults:
  - c ∈ [1e-3, 1e3];
  - w_i ∈ [1e-8, 1];
  - starts c = 1, ℓ = 1, w = 1e-3.
- ℓ is not fixed. If the optimizer ends on the bound (repository bound flag,
  relative tolerance 1e-5), the result is the LML maximum on ℓ = 18 with c and
  w_i free, and it is reported as such.
- No other kernel, optimizer restart, ℓ sweep, GP2, Student-t or post-hoc
  calibration is used.

**Models compared.**

- **B:** the reused, unconstrained Model B (ℓ ≈ 36.98); not retrained.
- **L18:** the constrained model.

## 4. Baseline reuse and integrity checks (before training)

1. The source checkpoint, frozen record, manifest and prediction arrays are read
   from `57963f4`.
   - The checkpoint SHA-256 must equal the hash in the source frozen record.
   - The frozen record's SHA-256 must equal the hash in the source manifest.
2. The split, the ZI buses, the sensor placement and the bus order must equal
   the source.
3. Training, calibration and test inputs are rebuilt with the source code.
   - Targets must be bit-identical to the stored ones.
   - The ZI input columns must be exactly 0.
   - The B checkpoint (7-day prediction batches) must reproduce its stored
     calibration-day and test-day means and variances: absolute tolerance 1e-12
     on the mean, relative tolerance 1e-9 on the variance.
4. L18's training matrix must be bit-identical to B's:
   - the scaled inputs and the normalized targets;
   - the input scaler and the target normalization.
   The two models then differ only in their hyperparameters.

## 5. Training diagnostics (training data only; frozen before evaluation)

For B (recomputed from its checkpoint) and L18:

- ℓ, c and w_i (normalized and in p.u.²), the bound flags, and ∂LML/∂log ℓ at
  the solution. A positive value at ℓ = 18 means that the bound is binding.
  The same for the shared-noise stage.
- **Training LML.** Normalized targets, summed over 43 outputs, with
  K_i = c·R + (w_i + α)I. It is decomposed into:
  - data fit −½ Σ_i y_iᵀ K_i⁻¹ y_i;
  - complexity −½ Σ_i log|K_i|;
  - the constant −(nT/2) log 2π.
  Totals and per bus are reported.
- **Effective degrees of freedom per output.** tr(c R K_i⁻¹) = Σ_j λ_j / (λ_j + w_i + α),
  where λ_j are the eigenvalues of c·R. Descriptive.
- The optimizer traces, iterations and convergence.

The L18 checkpoints, their SHA-256 and these diagnostics are written to
`frozen_record.json` before any calibration-day or test-day prediction of L18 is
computed.

## 6. Evaluation

The same quantities are computed on the 15 calibration days (held out from both
models) and on the 61 test days. Scopes: all 43 buses, the 30 unmeasured buses
and the 13 measured buses. Formulas are those of the two-stage experiment
(`two_stage/evaluation.py`) unless stated otherwise.

1. **Accuracy:** RMSE, MAE and bias.
2. **Probabilistic scores:**
   - mean and median NLPD, CRPS and RMS z;
   - coverage of central intervals at 50/80/90/95/99 %, with the Gaussian
     multiplier and 1.96 at 95 %;
   - mean interval widths and the mean absolute coverage error (MACE) over these
     five levels.
3. **Latent versus residual variance.** σ² = v_lat + w_i, reported per bus and
   pooled:
   - mean v_lat and w_i;
   - the latent share mean(v_lat)/mean(σ²);
   - the median over time of v_lat/σ².
   Only v_lat can vary over time.
4. **Per bus:** all of the above, plus the number of buses on which L18 is better
   than B in each of:
   - RMSE;
   - NLPD;
   - CRPS;
   - |log RMS z|;
   - |coverage₉₅ − 0.95|;
   - Spearman(σ, |e|).
5. **Daily:**
   - daily metrics per scope;
   - the share of days with RMS z in [0.8, 1.25];
   - the across-day Spearman correlation between daily RMS σ and daily RMSE:
     per bus (median over buses) and per scope.
6. **Temporal uncertainty** (per bus over all timesteps of the day set):
   - σ coefficient of variation;
   - σ p95/p5;
   - Spearman(σ, |e|);
   - medians over buses.
7. **Calibration curves.** σ deciles, pooled and within bus:
   - RMS σ against RMSE per decile;
   - ENCE;
   - top/bottom decile ratios of predicted RMS σ and of realized RMSE.
8. **Matched predictions.**
   - **Pairs.** For each bus, all pairs of predictions whose means differ by at
     most δ_i = 0.1 · RMSE_dev,i.
     - δ_i is taken from the source frozen record: Model B on the calibration
       days. The same δ_i is used for both models.
     - Each model forms pairs on its own means, as Model A did in the two-stage
       experiment.
     - Within a pair, "high" is the member with the larger σ.
   - **Reported quantities:**
     - concordance P(|e_high| > |e_low|), with ties counted as ½;
     - predicted uncertainty increase s = √(Σσ_high² / Σσ_low²);
     - realized RMSE increase r = √(Σe_high² / Σe_low²);
     - their ratio log r / log s: 1 means the predicted increase is fully
       realized, 0 means no realized increase.
   - **Breakdown.** Overall and in strata of the pair's σ ratio:
     [1, 1.1), [1.1, 1.25), [1.25, 1.5), [1.5, 2) and [2, ∞).
   - **Aggregation.** Pooled over buses (pairs weighted equally) and as the
     median over buses.
   - **Sensitivity.** Pairs from different days only.
9. **Day-block bootstrap.** Paired, 2 000 resamples of days, seed 20261208,
   95 % percentile intervals.
   - Differences L18 − B:
     - NLPD;
     - CRPS;
     - |log RMS z|;
     - |coverage₉₅ − 0.95|;
     - MACE;
     - bus-median Spearman(σ, |e|).
   - The relative RMSE change L18/B − 1 and the relative MAE change.
   - Computed separately for the 15 calibration days and the 61 test days.
10. **Representative daily plots.** Test days with the minimum, median and
    maximum daily mean of the summed noisy measured P (rule of the two-stage
    experiment, expected days 37, 345 and 12), and buses 39, 29 and 40.
    - Panels: the truth, both means with 95 % bands, and both σ with |e|.
11. **Runtime** of training and prediction.

## 7. Reading criteria (fixed in advance)

The primary set is the 61 test days, all 43 buses. The calibration days are a
second held-out set, reported in full with the same criteria. No parameter,
setting or criterion depends on either set.

- **(a) Accuracy not sacrificed.** The upper 95 % bound of the relative RMSE
  change (L18/B − 1) is at most +2 %. This non-inferiority margin is a
  convention, not a physical tolerance.
- **(b) Probabilistic quality not sacrificed.** None of these 95 % intervals of
  L18 − B lies entirely above 0:
  - NLPD;
  - CRPS;
  - |log RMS z|.
- **(c) More informative input-dependent uncertainty.** All of these:
  - the bus-median Spearman(σ, |e|) is higher for L18, with the 95 % interval of
    the difference above 0;
  - the pooled matched-pair concordance (all buses, all pairs) is higher for
    L18;
  - L18's pooled log r / log s is not lower than B's.

  Larger σ variability without these counts as variability, not information.
- **Conclusion.** "Restricting ℓ to ≤ 18 gives more informative uncertainty
  without sacrificing accuracy or calibration" requires (a), (b) and (c) on the
  test days. Each part is reported separately, whatever the outcome. The LML
  difference, c, w_i, the latent share and the effective degrees of freedom are
  used to explain the outcome, not to judge it.

Any deviation from this protocol is listed in the report.

## 8. Order of operations

1. Commit this protocol.
2. Verify the baseline artifacts. Train L18. Write the training diagnostics and
   the frozen record. Commit.
3. Evaluate B and L18 on the calibration and test days. Produce the figures.
4. Write the report. Run the tests. Commit and push.
