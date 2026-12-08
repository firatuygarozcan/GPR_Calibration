# Protocol: voltage-only GPR and normalization ablation (winter |V|)

Pre-registration. This file is committed before Models B–E are trained and
before any model is evaluated. Its SHA-256 is stored in the frozen record, and
the evaluation stage checks it.

**Status: diagnostic ablation.** The study does not try to improve performance
on the test days. No configuration is selected, tuned or added on the basis of
calibration-day or test-day results.

- **Test days.** The 61 winter test days were examined in earlier experiments:
  `experiment/two-stage-residual-gp`, `experiment/student-t-posthoc` and
  `experiment/lengthscale-upper-bound-18`. Results on them are
  **exploratory**, not an untouched confirmatory holdout.
- **Calibration days.** The 15 held-out calibration days are the **primary**
  day set for all diagnostic comparisons. Model A was evaluated on them before,
  but none of Models B–E was.
- **Training-only diagnostics.** The preprocessing diagnostics of section 3
  were computed before this protocol was written. They use training rows only
  and fit no model (`--stage diagnostics`). They fix the scale constants of
  section 4.

## 1. Research question

Why does the voltage-magnitude GPR show limited spatial and temporal
uncertainty sensitivity? The candidate causes are:

1. the inclusion of P and Q measurements in the input space;
2. input standardization;
3. output standardization;
4. interactions between input and output standardization.

**Uncertainty sensitivity** means how much the predictive SD σ varies:

- **temporally**: over time at one bus;
- **spatially**: across buses, including measured versus unmeasured buses.

It also covers whether this variation tracks the realized error. The study
separates:

- **error discrimination**: a larger σ marks a larger error (rank-based,
  scale-free);
- **variance magnitude**: σ is larger or more variable overall.

## 2. Fixed conditions (identical for all five models)

- **Target.** Winter |V| (clean, power-flow) at the 43 non-reference buses, in
  the layout's bus order.
- **Split.**

  | set | days |
  |---|---|
  | training (15) | 4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366 |
  | calibration (15, held out, primary) | 1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363 |
  | test (61, exploratory) | the original 61 winter test days |

- **Measurements.**
  - Same 13 measured buses: 2, 3, 8, 15, 22, 25, 27, 31, 32, 35, 40, 41, 42.
  - Same measurement-noise realizations: the training seed for training and
    calibration days, the test seed for test days.
  - The input matrices are rebuilt with the unchanged two-stage code
    (`two_stage/data.py` @ `57963f4`). No dataset is regenerated and no power
    flow is run: ground truth comes from the existing seasonal caches.
- **Inputs of B–E.** The 13 noisy |V| columns `bus_<b>_vm_pu` of the same input
  matrices: same rows, same noise values. They contain no P, no Q and no
  known-zero columns.
- **Inputs of A.** 43 columns:
  - 35 physical measurements: 11 P, 11 Q, 13 |V|. The P/Q of measured
    zero-injection buses 2 and 15 are replaced by known zeros.
  - 8 known-zero columns for zero-injection buses 2, 15, 18 and 38. They are
    exactly 0 after scaling.
- **Model.**
  - Kernel `c · RBF(ℓ)`: isotropic, with c and ℓ shared by all 43 outputs.
  - A learned White Noise w_i per bus.
  - Training jitter α = 1e-10, in the model's internal (scaled) units.
  - float64 throughout.
- **Procedure.** The repository's two-stage procedure (`pipeline.fit_gp`):
  1. The shared-noise GP is fitted by L-BFGS-B on the exact LML (single
     start; c = 1, ℓ = 1, w = 1e-3 internal).
  2. The per-output-noise GP is warm-started from it and optimized over
     (c, ℓ, w_1 … w_43).

  Settings:
  - scipy's default L-BFGS-B settings;
  - gradients from autograd (stage 1) or analytic (stage 2).
- **Length scale.** Learned freely within the repository bounds
  [1e-2, 1e3] in internal units. The upper bound of 18 from the previous
  experiment is **not** used.
- **Excluded.** GP2, Student-t, post-hoc calibration, ARD, additional kernels.
- **Model A.** Not retrained. It is the unconstrained 15-day GP1 (Model B) of
  `experiment/two-stage-residual-gp` @ `57963f4`, and its checkpoints and
  stored predictions are reused. The import checks:
  - source-file hashes against the source frozen record and manifest;
  - identical split, sensor placement, bus order and input columns;
  - training rows and targets rebuilt bit for bit;
  - calibration- and test-day predictions reproduced from the checkpoint
    (|Δμ| ≤ 1e-12 p.u., relative Δσ² ≤ 1e-9).

## 3. Preprocessing diagnostics (training rows only, already computed)

Files: `winter/preprocessing/`.

- **Per-feature diagnostics.**
  - `s_d` = SD of the noisy |V| input.
  - Clean SD (the power-flow |V| of the measured bus).
  - Noise SD (noisy − clean).
  - `SNR_d = var(clean) / var(noise)`.
- **The 13 |V| inputs.**
  - Noise SD ≈ 1.7e-3 p.u. at every bus.
  - Clean SD 1.2e-3 to 3.5e-3 p.u.
  - SNR 0.50 to 4.35 (median 1.51); 4 of 13 inputs have SNR < 1 (buses 2, 8,
    15, 32).
  - s_d ranges from 2.13e-3 to 3.88e-3 p.u. (ratio 1.82).
- **P and Q of Model A.** SNR ≈ 1e4 (noise share of feature variance below
  1e-4): practically noise-free.
- **Noise share of the expected squared pairwise distance**, for the 13 |V|
  inputs:
  - raw scaling: Σ σ²_noise,d / Σ s_d² = **0.366**;
  - standardized: mean_d σ²_noise,d / s_d² = **0.419**.

  Standardization reweights feature d by S_x² / s_d². That factor is 0.53 for
  high-SNR buses 40–42 and up to 1.75 for the low-SNR buses. Across the 13
  features, Spearman(reweighting factor, noise share) = 0.995. For Model A's
  standardized inputs the noise share is 0.156.
- **Pairwise distances** between the 1440 training rows (1,036,080 pairs).
  - Median 4.43 standardized, 0.0122 p.u. raw.
  - Median nearest-neighbour distance:
    - standardized: 1.72 with noisy inputs, 0.16 with clean inputs;
    - Model A space: 3.18 noisy, 1.70 clean.

  Measurement noise therefore sets a floor on how close two |V|-only inputs
  can be.
- **Targets.**
  - s_i = 1.22e-3 to 3.51e-3 p.u. (ratio 2.88).
  - S_y = sqrt(mean_i s_i²) = 2.118e-3 p.u.
  - s_i² / S_y² ranges from 0.33 to 2.74.
- **Input scale constant.** S_x = sqrt(mean_d s_d²) = 2.815e-3 p.u.

## 4. Configurations and scale adaptation

| Model | Inputs | Input preprocessing | Output preprocessing |
|---|---|---|---|
| A | P, Q, V (reused) | standardization (per feature) | standardization (per output) |
| B | V only | standardization (per feature) | standardization (per output) |
| C | V only | raw p.u. values | standardization (per output) |
| D | V only | standardization (per feature) | mean centring only |
| E | V only | raw p.u. values | mean centring only |

### 4.1 Exact reparameterization

**Raw p.u. inputs (C, E).** The model is the RBF GP on the raw p.u. inputs x:

    k(x, x') = c · exp(−‖x − x'‖² / (2 ℓ_pu²))

It is fitted through u = (x − m) / S_x, where m is the training mean and S_x a
single training-data scalar. Since ‖u − u'‖ = ‖x − x'‖ / S_x, it follows that
k(x, x') = c · exp(−‖u − u'‖² / (2 ℓ²)) with **ℓ_pu = S_x · ℓ**:

- The shift m has no effect, because the RBF kernel is translation-invariant.
- The common divisor S_x keeps every feature's relative weight exactly as in
  raw p.u. Only standardization by the per-feature s_d changes those weights.
- The repository start ℓ = 1 and bounds [1e-2, 1e3] in internal units are
  therefore the start **ℓ_pu = S_x = 2.815e-3 p.u.** and the bounds
  **[2.815e-5, 2.815] p.u.** of the raw-input model.

**Mean-centred outputs (D, E).** The model is the GP on y_i − ȳ_i in p.u. It
is fitted through y'_i = (y_i − ȳ_i) / S_y, with one scalar for all outputs.
Then:

- c_pu = S_y² · c;
- w_i,pu = S_y² · w_i;
- α_pu = S_y² · α;
- LML_pu = LML_internal − n · T · log S_y.

All outputs share the same divisor, so the outputs keep their raw relative
scale; only per-output division by s_i changes it. The start and bounds become:

- c: start S_y² = 4.486e-6 p.u.², bounds [4.486e-9, 4.486e-3] p.u.²;
- w_i: start 4.486e-9 p.u.², bounds [4.486e-14, 4.486e-6] p.u.²;
- jitter α_pu = 4.486e-16 p.u.².

**Standardized outputs (A, B, C).** For comparison, these are c_pu,i = s_i² · c
and w_i,pu = s_i² · w_i. The start, bounds and jitter scale with s_i².

### 4.2 Justification of the scale constants (training data only)

1. **Inputs.** With raw p.u. inputs, the mean squared pairwise distance over
   all training pairs is (2n/(n−1)) Σ_d s_d² = (2n/(n−1)) · D · S_x². In
   standardized units it is (2n/(n−1)) · D. The RMS pairwise distance of raw
   inputs is therefore exactly **S_x** times that of standardized inputs:
   - 0.01435 p.u. versus 5.10;
   - 5.10 internal units for both B and C.

   With S_x, the start and bounds of ℓ sit at the same position relative to the
   typical input distance in every configuration. If all s_d were equal, C
   would be identical to B. **B vs C therefore isolates the per-feature
   reweighting by S_x² / s_d².**
2. **Outputs.** S_y² is the mean of the per-output training variances. A
   common c_pu = S_y² · c therefore gives the average output the same prior
   amplitude as in the standardized model. If all s_i were equal, D would be
   identical to B. **B vs D therefore isolates the per-output prior amplitude.**
   - B: c_pu,i = c · s_i² (proportional to each bus's variance).
   - D: c_pu = c · S_y², common to all buses.

   The noise level w_i stays free per bus in both.
3. **Why the defaults must not be used on raw scales.** Applied literally to
   p.u. data, the repository defaults would confound the comparison:
   - **Length-scale start.** ℓ = 1 p.u. is 69 times the RMS pairwise distance.
     The kernel is then almost constant: the correlation at the median distance
     is 0.99993.
   - **c bounds.** The lower bound of c (1e-3 p.u.²) is 223 times the mean
     output variance, so c would be forced to a bound.
   - **Jitter.** α = 1e-10 p.u.² would be 2.2e-5 of the output variance,
     2.2e5 times the relative jitter of the standardized models.

   The scaled starts, bounds and jitter put every start, bound and jitter at the
   same position relative to the data scale.
4. **Why the reparameterization rather than literal p.u. arrays.** L-BFGS-B
   works on log-parameters, so the reparameterization is an exact translation
   of the log c, log ℓ and log w_i coordinates. Gradients are identical, and
   the bounds are translated with them. Only the stopping rule is not
   translation-invariant: it uses the relative reduction of f with
   max(|f|, 1). A literal p.u. objective is shifted by −nT log S_y ≈ +3.8e5 and
   would therefore stop under a looser absolute tolerance. Optimizing in
   internal units keeps the convergence criterion identical across A–E.
5. **Numerical stability.** Internal inputs and targets are O(1) in every
   configuration. The squared distances therefore do not suffer cancellation
   from raw values near 1.02 p.u.

### 4.3 What each comparison isolates (mathematical consequences, not results)

For output i, with R = RBF correlation on the training inputs, r* = RBF
correlation to a query x*, and λ_i = w_i / c (noise-to-signal ratio):

    mean_i(x*)   = ȳ_i + r*ᵀ (R + (λ_i + α/c) I)⁻¹ (y_i − ȳ_i)
    σ_i²(x*)     = c_pu,i · [1 − r*ᵀ (R + (λ_i + α/c) I)⁻¹ r*  + λ_i]

where c_pu,i = c · κ_i², with κ_i = s_i (standardized) or S_y (centred).

- **Within a bus.** The predictive mean and the time profile of σ_i depend
  only on (ℓ, λ_i). The amplitude c_pu,i is a constant factor per bus. Any
  rank-based, within-bus discrimination measure therefore depends on the
  output scaling **only** through the fitted ℓ and λ_i.
- **Across buses.** The allocation of σ depends on c_pu,i (∝ s_i² in B; common
  in D) and on λ_i.
- **Input scaling.** It changes R and r* (feature weights) and the fitted ℓ;
  output scaling does not enter there.
- **A vs B.** Both the input space (P and Q nearly noise-free versus noisy
  |V| only) and the dimensionality (35 versus 13 effective features) change.
  Length scales are compared only relative to input distances.

## 5. Validation checks (training stage; any failure stops the pipeline unless stated)

1. **Model A import.** As in section 2.
2. **Data.**
   - B–E use the 13 |V| columns of the same training rows, in measured-bus
     order.
   - All trained models see identical raw training inputs and targets.
3. **Scaling.**
   - B's scaled inputs and targets are bit-identical to the repository's
     `StandardScaler` and per-output normalization.
   - C and E inputs equal (x − m) / S_x.
   - D and E targets equal (y − ȳ) / S_y.
   - The shared and per-output stage of each model use the same scaling and the
     same internal `KernelSpec`.
4. **Literal p.u. equivalence** (each of B–E, at the fitted hyperparameters,
   independent NumPy/SciPy implementation on p.u. arrays without any scaling
   object):
   - (a) **Kernel matrix.** The RBF kernel on the raw, uncentred training
     inputs uses ℓ_pu for C/E and per-feature ℓ · s_d for B/D. It equals the
     model's internal kernel: max abs difference / c ≤ 1e-12.
   - (b) **LML.** The per-output LML in p.u. is computed by Cholesky on the
     centred p.u. targets with c_pu,i, w_i,pu and α_pu. Its sum equals
     LML_internal − n Σ_i log κ_i (relative difference ≤ 1e-9).
   - (c) **Predictions on the first training day.** The literal p.u.
     predictive mean and variance equal `model.predict`:
     - |Δμ| ≤ 1e-9 p.u.;
     - relative Δσ² ≤ 1e-6.
5. **Jitter sensitivity** (reported; it does not stop the pipeline). At the
   fitted hyperparameters, α is multiplied by 0 and by 100, and the predictive
   SD and mean on the training rows and the LML are recomputed. The jitter is
   called negligible if:
   - the maximum relative SD change is ≤ 1e-3;
   - the maximum |Δμ| is ≤ 1e-6 p.u.
6. **Optimizer start** (reported; it never selects a model).
   - The two-stage fit is repeated with the shared-stage start ℓ = 0.1 and
     ℓ = 10 (internal; c and w at their defaults).
   - The reported model is always the default-start fit.
   - Reported per restart: ΔLML_internal and |Δ log ℓ|, |Δ log c| and
     max |Δ log w_i| relative to the default-start fit.
   - A restart with an LML more than 1 nat higher is flagged as a local
     optimum of the default-start fit.
7. **Bounds and convergence.**
   - Bound flags for c, ℓ and every w_i in both stages (repository tolerance:
     relative 1e-5).
   - Distance of log ℓ to its bounds.
   - L-BFGS-B success, status and message, iterations and function
     evaluations.
   - max |∂LML/∂ log θ| at the optimum.

   A parameter at a bound is reported and discussed, not changed.
8. **Checkpoint reload.** The reloaded per-output checkpoint has the identical θ
   and reproduces the training-day predictions bit for bit.

## 6. Training diagnostics

For each model:

- **Hyperparameters**:
  - internal values;
  - ℓ_pu (C/E) or per-feature ℓ · s_d (A, B, D);
  - c_pu,i, w_i,pu and λ_i per bus.
- **Training LML.**
  - Internal value.
  - Jacobian term −n Σ_i log κ_i.
  - **LML_pu** (comparable across all five models, which share the same p.u.
    targets).
  - Decomposition into data fit, complexity and constant.
  - Effective degrees of freedom tr(K_f K_i⁻¹) per bus.
  - Note: A conditions on other inputs, so A vs B LML_pu compares two
    covariate sets for the same targets.
- **Length scale relative to input distances,** in the model's own (internal)
  input space:
  - ℓ / median pairwise distance;
  - ℓ / RMS pairwise distance;
  - ℓ / median nearest-neighbour distance (training rows);
  - RBF correlation at the median pairwise and median nearest-neighbour
    distance.

  Absolute ℓ values are not compared across input spaces of different
  dimension or scaling.

## 7. Evaluation

All predictions are in p.u.: the mean, latent variance, White Noise and
predictive variance = latent + w_i,pu. A's predictions are the stored arrays,
verified by reproduction. B–E are predicted from their frozen checkpoints in
7-day batches. Each day set is evaluated separately:

- calibration days (primary);
- test days (exploratory).

Scopes are all 43 buses, the 30 unmeasured buses and the 13 measured buses.

1. **Point accuracy.** RMSE, MAE (pooled, per bus, per day).
2. **Probabilistic scores.** Gaussian NLPD and CRPS (pooled, per bus, per day);
   median NLPD.
3. **Intervals.**
   - Coverage and mean width of central intervals at 50, 80, 90, 95 and 99 %;
   - MACE;
   - reliability curve at 5–95 % (steps of 5) and 99 %;
   - RMS z.
4. **Per-bus predictive SD.** RMS σ_i, plus σ_i quantiles over time.
5. **Measured vs unmeasured uncertainty.**
   - RMS σ by scope;
   - ratio RMS σ(unmeasured) / RMS σ(measured), compared with the same ratio of
     RMSE.
6. **Learned variance components.**
   - c_pu,i and w_i,pu;
   - mean latent and White-Noise variance by scope and bus;
   - latent share of the predictive variance (mean, median, 95th percentile).
7. **Temporal uncertainty variability** per bus:
   - CV of σ_i(t);
   - σ p95/p5;
   - CV of the latent SD.

   Bus medians are reported by scope.
8. **Correlation between σ and |e|.**
   - Spearman(σ_i(t), |e_i(t)|) per bus over time; bus median, minimum,
     maximum and number of positive buses.
   - Pooled Spearman and Pearson over all (t, i) in a scope.
9. **Pairwise uncertainty ranking accuracy.**
   - (a) **Temporal, within bus.** Harrell's C: over all pairs of time steps
     at a bus with |e| differing, the fraction where the larger σ goes with the
     larger |e| (σ ties count ½). Computed exactly from Kendall's τ_b and the
     tie counts. Reported per bus, as the bus median by scope, and as the
     number of buses above 0.5.
   - (b) **Cross-bus, within time step.** The same C over the pairs of buses
     in a scope at one time step, averaged over time steps.
   - (c) **Spatial.** Spearman over buses of RMS σ_i versus RMSE_i, by scope.
10. **Matched-prediction analysis.** Unchanged two-stage procedure.
    - Within a bus, pairs of predictions with |μ_a − μ_b| ≤ δ_i.
      δ_i = 0.1 × A's calibration-day RMSE per bus, from the source frozen
      record; it is the same for all five models.
    - Reported:
      - predicted σ ratio;
      - realized RMSE ratio;
      - concordance;
      - log r / log s (ideal 1; scale-free);
    - for all pairs and cross-day pairs, per σ-ratio stratum.
11. **Calibration curves.** Within-bus σ deciles: RMS σ vs RMSE per bin, and
    log-log slope.
12. **Day-block bootstrap.** 2000 resamples of days, seed 20261208, with the
    same resamples for all models. 95 % intervals for the differences of the
    five comparisons (section 8):
    - NLPD, CRPS, |log RMS z|, |coverage₉₅ − 0.95|;
    - relative RMSE and MAE change;
    - MACE;
    - bus-median Spearman(σ, |e|).
13. **Per-bus wins.** For each comparison, the number of buses with:
    - lower RMSE, NLPD and CRPS;
    - RMS z closer to 1;
    - coverage₉₅ closer to 0.95;
    - higher Spearman;
    - higher temporal C.
14. **Representative daily plots.** Truth, predictive mean and 95 % interval
    for all five models.
    - Calibration days at ranks 0, 7 and 14 of the daily mean summed noisy
      measured P (two-stage rule): days 38, 1 and 357.
    - Test days 37, 345 and 12 (exploratory).
    - Buses 39 (unmeasured, largest RMSE), 29 (unmeasured, smallest) and 40
      (measured, largest).
15. **Training LML.** LML_pu for all five models (section 6).

### 7.1 Discrimination versus magnitude (pre-specified reading rule)

- **Magnitude measures.** RMS σ, interval width, RMS z, coverage.
- **Scale-free variability.** σ CV and p95/p5. They are invariant to a constant
  factor on σ, but not to an added constant variance.
- **Discrimination measures.** Rank-based and invariant to any increasing
  transformation of σ within a bus:
  - within-bus Spearman;
  - temporal C;
  - matched-pair concordance;
  - log r / log s;
  - calibration-curve slope.
- **Spatial discrimination.** Cross-bus C and spatial Spearman.

A comparison is said to show **better error discrimination** only if:

- the bus-median within-bus Spearman improves, with its bootstrap interval
  excluding 0;
- the temporal C improves at a majority of buses in the scope.

An increase in σ magnitude or σ CV without these improvements is reported as
**larger (or more variable) variances without better error discrimination**.
Changes in NLPD or CRPS are attributed to magnitude, discrimination or the mean
only on the basis of these measures.

## 8. Comparisons

| Comparison | Effect |
|---|---|
| B − A | removing P and Q inputs |
| C − B | input standardization (standardized outputs) |
| D − B | output standardization (standardized inputs) |
| E − C | output standardization (raw p.u. inputs) |
| E − D | input standardization (mean-centred outputs) |

An interaction is examined by comparing (E − C) with (D − B), and (E − D) with
(C − B).

**Hypotheses** (stated before training; the report states for each whether the
results support it, contradict it, or leave it open):

- **H1 (P/Q).** P and Q are nearly noise-free, and the |V| inputs have SNR
  0.5–4.4.
  - Removing P and Q should raise RMSE.
  - It should change the input geometry: a noise floor on nearest-neighbour
    distances.
  - Whether this raises or lowers σ variability is open.
- **H2 (input standardization).** Standardization upweights noise-dominated
  |V| inputs (noise share of E d² from 0.366 to 0.419).
  - Effects should be small and should act through R, r* and ℓ.
- **H3 (output standardization).** Mean centring forces a common prior
  amplitude, where standardization gives an amplitude ∝ s_i² (s_i²/S_y² in
  [0.33, 2.74]).
  - This should mainly change the cross-bus allocation of σ.
  - Within-bus discrimination should change only through the fitted ℓ and λ_i.
- **H4 (interaction).** If the effects are additive, E − C ≈ D − B and
  E − D ≈ C − B.

## 9. Deliverables

Everything goes under `results/voltage_only_normalization/winter/`:

| Directory or file | Contents |
|---|---|
| `preprocessing/` | training-only diagnostics |
| `inputs/` | Model A provenance, checkpoints, extracted arrays |
| `checkpoints/` | B–E, shared and per-output stage |
| `models/` | hyperparameters in internal and physical units, per-bus tables, LML terms, optimization logs, restart and jitter checks |
| `validation/` | every check of section 5 and of the evaluation stage |
| `predictions/` | B–E per day set, p.u. |
| `metrics/{calibration,test}_days/` | the metrics of section 7 |
| `figures/` | figures |
| `frozen_record.json`, `manifest.json` | records |
| `REPORT.md` | the report |

Code:

- `src/gpr_calibration/voltage_only/`;
- `scripts/run_voltage_only_experiment.py`;
- tests in `tests/test_voltage_only.py`.

Earlier experiments are not modified.

## 10. Deviations

The report lists every deviation from this protocol with its reason. No
deviation may depend on calibration-day or test-day results of B–E.
