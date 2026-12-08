# Protocol: post-hoc Student-t predictive distribution for the GPR

Pre-registration. Committed before the calibration stage of this experiment and
before any test-day evaluation of it. Its SHA-256 is stored with the frozen
calibration parameters and is checked by the test stage.

**Status: exploratory.**

- **Test days.** The 61 winter test days were already examined in earlier
  experiments of this repository, including the Model B results of
  `experiment/two-stage-residual-gp`. Those results show Model B's coverage
  pattern across levels (over-coverage at 50 %, under-coverage at 99 %), which
  is part of the motivation for this experiment.
- **Calibration days.** Before this protocol, an exploratory analysis fitted a
  Student-t to Model B's standardized residuals on the same 15 calibration
  days. It found ν ≈ 7.3, scale ≈ 0.83, and a held-out NLPD gain of about
  0.02 nats over the Gaussian with a 2-fold day split. That analysis also
  motivated this experiment.

No test-day information was used to choose the method or its settings below.

## 1. Question

Does replacing the Gaussian predictive distribution of the existing GPR with a
Student-t distribution improve the probabilistic predictions? The GPR mean and
variance stay unchanged. The answer must separate two possible sources of gain:

- **rescaling** the variance, measured by a Gaussian with an optimized global
  scale;
- **changing the shape**, measured by Student-t against that rescaled Gaussian.

## 2. What is reused, unchanged

The setting is Model B of `experiment/two-stage-residual-gp` (commit `57963f4`):

- winter season, |V| at all 43 non-reference buses;
- 15 GP1 training days, 15 calibration days (the "residual days" there) and 61
  test days;
- the original sensor placement and measurement-noise realizations;
- zero-injection treatment: P/Q at buses 2, 15, 18 and 38 are known exact zeros,
  measured |V| keeps its noise.

| set | days |
|---|---|
| GP1 training (15) | 4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366 |
| calibration (15) | 1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363 |
| test (61) | the original 61 winter test days |

The following are reused as they are:

- the frozen GP1 checkpoint `voltage_gp1_15days_per_output.pth` (shared RBF,
  per-output learned White Noise);
- its calibration-day predictions (`development_arrays.npz`);
- its test-day predictions (`test_predictions.npz`).

Model B's predictive mean μ and its raw predictive variance σ² (latent variance
plus White Noise) are used without modification. There is no new GPR training,
no kernel optimization, no GP2, no feature search and no earlier calibration or
heteroscedasticity method.

## 3. Integrity and compatibility checks (before calibration)

1. The source files are read from commit `57963f4`. The SHA-256 of the
   checkpoint must equal the hash in the source `frozen_record.json`. The
   frozen record's SHA-256 must equal the hash in the source `manifest.json`.
2. The split is rebuilt on this branch and must equal the source split.
3. The inputs and targets of the calibration and test days are rebuilt on this
   branch with the source procedure (same network, ground truth, sensor
   placement, noise seeds, verbatim `zero_injection.py` from `e902c52`).
   - The targets must be bit-identical to the stored `y`.
   - All known-zero input columns must be exactly 0.
   - The checkpoint, predicting in 7-day batches as in the source, must
     reproduce the stored means and variances. Tolerances: 1e-12 p.u. on the
     mean; relative 1e-9 on the variance.
4. Bus order: the checkpoint target columns, the stored `bus_order` and the
   layout's target buses must agree.
5. The Model B arrays used here (y, μ, σ², day, step, bus order) are extracted
   to the experiment directory with their SHA-256. All later stages read only
   these extracted arrays and the frozen parameters.

Any failed check stops the run.

## 4. Predictive distributions

Notation: y is the true |V|, μ the GPR mean, σ the GPR predictive standard
deviation, z = (y − μ)/σ.

| name | distribution | location | scale | predictive SD |
|---|---|---|---|---|
| **G** (original GPR, Model B) | N(μ, σ²) | μ | σ | σ |
| **G_c** (rescaled Gaussian) | N(μ, (cσ)²) | μ | cσ | cσ |
| **T** (post-hoc Student-t) | t_ν(μ, (kσ)²) | μ | kσ | kσ·√(ν/(ν−2)) |

The Student-t density is

    p(y) = Γ((ν+1)/2) / (Γ(ν/2) √(νπ) · kσ) · [1 + ((y−μ)/(kσ))² / ν]^(−(ν+1)/2)

The scale kσ is not the standard deviation. The predictive SD is
kσ·√(ν/(ν−2)), finite only for ν > 2.

All three distributions share the same location μ, so means, RMSE and MAE are
identical by construction; this is verified.

### Parameter estimation (calibration days only, all buses pooled, 61 920 predictions)

- **G_c:** c minimizes the mean Gaussian NLPD. The closed form is
  c² = mean(z²).
- **T:** (ν, k) minimize the mean Student-t NLPD:

      L(ν, k) = mean_n [ −log f_ν(z_n / k) + log k ] + mean_n log σ_n + const

  where f_ν is the standard t density.
  - Parametrization: ν = 2 + exp(a) and k = exp(b), with bounds
    ν ∈ [2.001, 1000] and k ∈ [0.01, 100].
  - Optimizer: L-BFGS-B from ν = 8, k = 1.
  - A profile of L over a grid of ν, with k re-optimized at each value,
    checks that the optimum is global.
  - If ν reaches its upper bound, T is practically Gaussian. This is reported
    as such; nothing is changed.
- The parameters are shared by all buses and all timesteps. Each prediction has
  equal weight.

### Day-blocked cross-validation (calibration days only)

- **Folds:** leave one calibration day out, 15 folds. In each fold, c and (ν, k)
  are re-estimated on 14 days and G, G_c and T are evaluated on the held-out
  day.
- **Reported:**
  - pooled held-out NLPD, CRPS, coverage and mean absolute coverage error;
  - per-fold parameters;
  - the number of held-out days on which T beats G and on which it beats G_c
    (NLPD).
- **Use:** the cross-validation only assesses generalization. It does not
  select between models. The final parameters are fitted on all 15 calibration
  days in every case.

The final parameters, the protocol hash and the hashes of the extracted arrays
are written to `frozen_parameters.json` before the test arrays are read for
evaluation.

## 5. Test evaluation (61 test days, 5 856 timesteps × 43 buses)

### Scopes

All 43 buses, the 30 unmeasured buses and the 13 measured buses.

### Metrics, for G, G_c and T

1. **Accuracy:** MAE, RMSE and bias. These must be identical across the three
   models.
2. **Coverage** of central intervals at 50, 80, 90, 95 and 99 %.
   - G and G_c use the Gaussian multiplier, with 1.96 at 95 % (repository
     convention).
   - T uses t_ν quantiles × kσ.
   - Also reported: the mean absolute coverage error (MACE) over these five
     levels, and the mean interval widths at each level.
3. **Proper scores:**
   - mean NLPD and median NLPD;
   - CRPS. The Student-t CRPS uses the closed form of Jordan, Krüger & Lerch
     (2019), verified against numerical integration in the unit tests.
4. **Variance calibration:** RMS of (y − μ)/SD, where SD is each model's
   predictive standard deviation.
5. **Paired day-block bootstrap:**
   - 2 000 resamples of the 61 test days, seed 20261208;
   - differences T − G, T − G_c and G_c − G;
   - metrics: NLPD, CRPS and MACE;
   - 95 % percentile intervals.
6. **Per-bus calibration:**
   - per-bus NLPD, CRPS, coverage at all levels and MACE;
   - the number of buses on which T beats G and on which it beats G_c.
7. **Daily calibration:**
   - per-day NLPD, CRPS, coverage at 50/95/99 % and MACE (all buses);
   - the number of days on which T beats G and on which it beats G_c.
8. **Standardized residuals and tails:**
   - distribution of z and its excess kurtosis;
   - observed against predicted exceedance P(|z| > q) for q = 1, 2, 3, 4, 5;
   - PIT histograms.
9. **Reliability diagram:** observed against nominal central coverage on a fine
   grid of levels, per scope.
10. **Representative days:** the same days and buses as in the two-stage
    experiment.
    - Days: minimum, median and maximum daily mean of the summed noisy measured
      P inputs. The ranking is recomputed from the rebuilt inputs and checked.
    - Buses: 39, 29 and 40.
11. **Ranking (stated, not tested for improvement):**
    - The scale and shape parameters are shared, so every model's SD is a
      positive constant times σ, and its interval half-width is a constant
      times σ at every level.
    - The rank order of uncertainties over time and buses is therefore
      identical for G, G_c and T, and none of them can improve temporal
      uncertainty ranking or input-dependent calibration.
    - Spearman(SD, |e|) is reported once to show that it is identical.
12. **Runtime:** calibration, cross-validation and evaluation times.

## 6. Reading criteria (fixed in advance)

- **Shape effect** = T − G_c. **Rescaling effect** = G_c − G.
- **"T genuinely improves over both"** requires all of the following, on all 43
  buses pooled:
  - T's NLPD is lower than G's and lower than G_c's, with the 95 % bootstrap
    interval of both differences below 0;
  - T's MACE is lower than G's and lower than G_c's, with the same interval
    condition.
- CRPS is a secondary criterion. A CRPS difference whose interval contains 0 is
  reported as "no CRPS effect".
- Per-bus, daily, scope-level and tail results are reported in full, whether
  they agree with the pooled result or not.
- No parameter, level, metric or criterion is changed after the test results
  have been seen. Any deviation from this protocol is listed in the report.

## 7. Order of operations

1. Commit this protocol.
2. Import and verify the artifacts; extract the Model B arrays.
3. Calibration stage: fit the parameters, run the cross-validation and profile,
   write `frozen_parameters.json`, commit.
4. Test stage: verify all hashes, evaluate, produce figures.
5. Write the report, run the tests, commit and push.
