# Constrained RBF length scale (ℓ ≤ 18): winter |V| GPR

**Branch:** `experiment/lengthscale-upper-bound-18`, based on `4cc273c`.

**Baseline:** the unconstrained 15-day Gaussian GPR, Model B of `experiment/two-stage-residual-gp` (ℓ ≈ 36.98), reused without retraining.

**The single change:** `length_scale_bounds = (1e-2, 18.0)` in both optimization stages; final ℓ = 18.000.

**Status:** exploratory sensitivity experiment. It does not try to establish 18 as an optimal value.

**Protocol:** [PROTOCOL.md](../PROTOCOL.md), committed before training and evaluation. Its SHA-256 is checked by the evaluation stage.

## Summary

- **The bound is active.** The optimizer ends at ℓ = 18.000, on the upper bound, with ∂LML/∂log ℓ = +1938 (the shared-noise stage also ends on the bound, +1855). L18 is therefore the LML maximum on ℓ = 18 with c and w_i free. Its training LML is 563.2 nats below B's.
- **How c and w adapt.** The signal variance falls from c = 9.24 to 1.77 (×0.19), while c/ℓ², the prior variance of the latent function's slope, changes much less (×0.81). 43 of 43 White Noise variances fall slightly (median ratio L18/B 0.961, range 0.917–0.967). The effective degrees of freedom per output rise from 89 to 150 (median).
- **Uncertainty becomes more input-dependent but not larger.** On the test days the latent share of the mean predictive variance rises from 7.1 % to 12.9 %, and the median per-bus coefficient of variation of σ over time from 5.0 % to 8.9 %. The RMS σ changes by only +0.3 %.
- **σ tracks the error slightly better.** The bus-median Spearman(σ, |e|) rises from 0.050 to 0.077 (difference +0.027 [+0.016, +0.041]), and it is higher on 43 of 43 buses. In matched predictions, L18's predicted increases are realized more closely in the strata with a σ ratio of 1.25 or more. However, these strata hold only 1.4 % of L18's pairs, and the overall concordance stays at chance: 0.4998 for B and 0.5037 for L18.
- **Accuracy and calibration deteriorate.** The test-day RMSE rises by +3.30 [+1.72, +4.96] % (95 % interval). NLPD rises by +0.0166 [+0.0081, +0.0254] and CRPS by +2.2 %. RMS z rises from 1.076 to 1.088. L18 has a lower RMSE on 0 of 43 buses, a lower NLPD on 0 and a lower CRPS on 0.
- **The variation of σ is still far too small.** Within each bus, the top σ decile predicts 1.25× the bottom decile's RMS σ (B: 1.13×), while the realized RMSE ratio is 1.93× (B: 1.64×).
- **Pre-registered reading (61 test days, all buses).** (a) accuracy: **not met**; (b) probabilistic quality: **not met**; (c) more informative uncertainty: **not met** (two of its three parts met). The conclusion "restricting ℓ to ≤ 18 gives more informative uncertainty without sacrificing accuracy or calibration" is **not supported**. The 15 calibration days point the same way: (a) **not met**, (b) **not met**, (c) **not met**.

**Answer to the research question.** A smaller ℓ makes the predictive σ vary more with the operating condition, and this variation is partly informative: it ranks errors better on every bus. The gain is small, and it comes with a significant loss of point accuracy and of the probabilistic scores. The model does not become more uncertain overall. Instead, the optimizer lowers c and the White Noise and moves part of the predictive variance from the constant noise term to the input-dependent latent term. The constrained model is less supported by the training data (lower LML), and the held-out days confirm the loss.

## 1. Setup and verification

The configuration is Model B (`GP1`) of `experiment/two-stage-residual-gp`, unchanged:

- winter |V| at the 43 non-reference buses;
- the 15 training / 15 calibration / 61 test day split;
- the same input features, sensors, measurement-noise realizations and normalization;
- exact-zero P/Q at buses 2, 15, 18 and 38;
- a shared isotropic RBF kernel c·RBF(ℓ) with a per-bus White Noise w_i;
- the repository's two-stage fit: a shared-noise GP from c = 1, ℓ = 1, w = 1e-3, then the per-output-noise GP warm-started from it.

The full specification is in [PROTOCOL.md](../PROTOCOL.md), committed before training.

**Baseline reuse.** B was not retrained. Its checkpoints and prediction arrays were read from `experiment/two-stage-residual-gp` at `57963f4`. The following checks passed (24 recorded in `inputs/provenance.json`):

- the checkpoint, frozen-record and manifest hashes;
- the split, ZI buses, sensors and bus order;
- bit-identical rebuilt targets;
- exactly-zero ZI inputs;
- B's calibration-day and test-day means and variances, which the checkpoint reproduces bit-identically.

L18's scaled training inputs, normalized targets, scaler and normalization are bit-identical to B's (`validation/training_checks.json`), so the two models differ only in their hyperparameters. The L18 checkpoints and training diagnostics were written to `frozen_record.json` before any held-out prediction of L18. The evaluation stage verifies the protocol hash and all checkpoint hashes.

**Matching tolerance.** δ_i = 0.1 · RMSE_dev,i of B, taken from the source frozen record. It is the same for both models: 0.20–0.66 × 1e-4 p.u.

## 2. The single change and the training diagnostics

`length_scale_bounds = (1e-2, 18)` replaces the default (1e-2, 1e3). It is used in both the shared-noise and the per-output-noise optimization. Starts, c bounds and w bounds are unchanged, and ℓ is not fixed.

| training data only | B | L18 |
|:--|--:|--:|
| length scale ℓ | 36.979 | 18.000 |
| ℓ on the upper bound (rtol 1e-5) | False | True |
| ∂LML/∂log ℓ at the solution | -0.017 | +1938.0 |
| signal variance c (normalized) | 9.241 | 1.769 |
| c/ℓ² (prior slope variance) | 0.00676 | 0.00546 |
| w_i median (min–max), normalized | 0.0287 (0.0224–0.0534) | 0.0275 (0.0215–0.0516) |
| w_i median, 1e-8 p.u.² | 10.60 | 10.19 |
| w_i/(c + w_i) median | 0.0031 | 0.0153 |
| max \|∂LML/∂log c\|, max \|∂LML/∂log w_i\| | 0.004, 0.005 | 0.019, 0.040 |
| training LML (43 outputs) | 15843.85 | 15280.66 |
|   data fit −½ Σ yᵀK⁻¹y | -30960.02 | -30960.23 |
|   complexity −½ Σ log\|K_i\| | 103704.54 | 103141.56 |
|   constant −(nT/2) log 2π | -56900.67 | -56900.67 |
| effective dof per output, median (min–max) | 89.2 (70.0–98.4) | 150.1 (115.0–166.0) |
| eigenvalues of c·R above the median w_i | 63 | 111 |
| share of the 10 largest eigenvalues | 0.994 | 0.973 |
| shared-noise stage: ℓ, c, w | 35.90, 8.786, 0.0303 | 18.00, 1.796, 0.0289 |
| shared-noise stage: LML, ∂LML/∂log ℓ | 15037.8, -0.013 | 14514.3, +1855.2 |
| per-output stage: L-BFGS-B iterations, converged | 11, True | 10, True |

Figure: [training diagnostics](figures/training_diagnostics.png). It shows:

- the per-bus w_i;
- the effective dof;
- the per-bus change of the LML terms;
- the eigenvalue spectrum of c·R.

![training diagnostics](figures/training_diagnostics.png)

**Length scale.** Both stages end on the bound with a large positive gradient. Left free, the LML would increase ℓ, back towards B's 36.98.

- The per-output stage starts at the shared-stage optimum, already on the bound, and does not leave it.
- L18 is therefore equivalent to fixing ℓ = 18 and optimizing c and w_i. With this single start, the constraint does not lead the optimizer to a different interior optimum.

**Signal variance and White Noise.** c falls by a factor 5.2. For the RBF kernel c·exp(−r²/2ℓ²), the prior variance of the latent function's derivative along any input direction is c/ℓ² (Rasmussen & Williams 2006, §9.4). c/ℓ² changes by only a factor 0.81.

- The standardized inputs of the training days span a small range relative to both length scales. In that range, the data mainly constrain the local slope of the function, not its amplitude. The optimizer keeps the slope scale and lowers the amplitude.
- The White Noise is nearly unchanged: L18/B = 0.961 (median), between 0.917 and 0.967 on every bus.
- w_i is not used to absorb the added flexibility. It falls slightly because the more flexible latent function explains slightly more of the training targets.

**LML decomposition.** The LML of L18 is 563.2 nats lower. Almost all of the difference is in the complexity term, which changes by -563.0 nats; the data-fit term changes by -0.20 nats.

This equality is not an empirical finding:

- At any stationary point where c and all w_i are free and inside their bounds, scaling every K_i by a common factor leaves the LML stationary.
- This forces Σ_i y_iᵀK_i⁻¹y_i = nT, so the data-fit term equals −nT/2 = -30960 for every such optimum.
- The decomposition therefore cannot show "equal fit, more complexity". With a free signal scale, the LML comparison reduces to the log-determinant of the optimally rescaled covariance.

What it does show:

- At ℓ = 18 the prior that best explains the targets is less concentrated:
  - 111 instead of 63 eigenvalues exceed the median noise level;
  - the effective dof rise from 89 to 150 per output.
- This prior is less probable under the marginal likelihood, which is the usual Occam reading of the LML (Rasmussen & Williams 2006, §5.4.1).
- Per bus, ΔLML lies between -25.2 and +11.7 nats. It is positive on 9 buses (35, 36, 37, 38, 39, 40, 41, 42, 43).
- These per-bus terms are evaluated at each model's joint optimum. They are not separate per-bus fits, because the shared c and ℓ couple all outputs and only the sum is optimized.
- These are exactly the 9 buses with the largest held-out RMSE increase (section 3.3). A higher per-bus training LML term therefore does not mean better held-out accuracy at that bus.

## 3. Results

The 61 test days are the primary set. The 15 calibration days are a second held-out set; neither model was trained or tuned on them. Units: RMSE, MAE, bias, CRPS, widths and σ are in 1e-4 p.u. NLPD is in nats for |V| in p.u. Coverage uses central Gaussian intervals; MACE is the mean absolute coverage error over the 50/80/90/95/99 % levels.

### 3.1 Accuracy, probabilistic scores, coverage and widths

**61 test days**

| buses | model | RMSE | MAE | bias | NLPD | median NLPD | CRPS | RMS z | cov50 | cov80 | cov90 | cov95 | cov99 | width95 | MACE | RMS σ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| all 43 | B | 4.176 | 2.939 | 0.246 | -6.4656 | -6.7777 | 2.1319 | 1.076 | 52.8 % | 81.5 % | 89.7 % | 93.8 % | 97.5 % | 14.24 | 1.47 % | 3.798 |
| all 43 | L18 | 4.314 | 3.000 | 0.290 | -6.4489 | -6.7693 | 2.1779 | 1.088 | 52.5 % | 81.0 % | 89.4 % | 93.4 % | 97.3 % | 14.29 | 1.47 % | 3.810 |
| 30 unmeasured | B | 4.117 | 2.897 | 0.213 | -6.4700 | -6.7810 | 2.1047 | 1.074 | 53.2 % | 82.0 % | 89.9 % | 93.9 % | 97.4 % | 14.16 | 1.58 % | 3.759 |
| 30 unmeasured | L18 | 4.242 | 2.955 | 0.256 | -6.4544 | -6.7741 | 2.1484 | 1.085 | 52.9 % | 81.4 % | 89.6 % | 93.6 % | 97.3 % | 14.22 | 1.57 % | 3.775 |
| 13 measured | B | 4.308 | 3.037 | 0.320 | -6.4553 | -6.7633 | 2.1945 | 1.081 | 51.8 % | 80.6 % | 89.2 % | 93.5 % | 97.5 % | 14.44 | 1.23 % | 3.886 |
| 13 measured | L18 | 4.474 | 3.103 | 0.366 | -6.4364 | -6.7500 | 2.2461 | 1.096 | 51.4 % | 80.1 % | 88.8 % | 93.1 % | 97.3 % | 14.47 | 1.25 % | 3.891 |

**15 calibration days**

| buses | model | RMSE | MAE | bias | NLPD | median NLPD | CRPS | RMS z | cov50 | cov80 | cov90 | cov95 | cov99 | width95 | MACE | RMS σ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| all 43 | B | 3.902 | 2.770 | 0.214 | -6.5588 | -6.7973 | 1.9964 | 0.983 | 54.9 % | 83.2 % | 91.9 % | 95.6 % | 98.5 % | 14.29 | 2.23 % | 3.810 |
| all 43 | L18 | 4.082 | 2.842 | 0.244 | -6.5368 | -6.7905 | 2.0536 | 0.999 | 54.7 % | 82.5 % | 91.4 % | 95.3 % | 98.4 % | 14.38 | 1.89 % | 3.835 |
| 30 unmeasured | B | 3.835 | 2.727 | 0.188 | -6.5642 | -6.7979 | 1.9675 | 0.980 | 55.4 % | 83.5 % | 92.1 % | 95.8 % | 98.5 % | 14.20 | 2.47 % | 3.771 |
| 30 unmeasured | L18 | 4.002 | 2.796 | 0.217 | -6.5432 | -6.7926 | 2.0224 | 0.994 | 55.1 % | 82.9 % | 91.7 % | 95.4 % | 98.4 % | 14.30 | 2.14 % | 3.799 |
| 13 measured | B | 4.051 | 2.870 | 0.273 | -6.5462 | -6.7951 | 2.0630 | 0.990 | 53.8 % | 82.4 % | 91.3 % | 95.3 % | 98.5 % | 14.49 | 1.66 % | 3.900 |
| 13 measured | L18 | 4.261 | 2.947 | 0.307 | -6.5220 | -6.7800 | 2.1257 | 1.009 | 53.6 % | 81.7 % | 90.8 % | 94.9 % | 98.4 % | 14.55 | 1.34 % | 3.918 |

- **Accuracy.** L18's RMSE is higher in every scope and on both day sets. On the test days it is +3.0 % at unmeasured buses and +3.8 % at measured buses.
- **Interval widths.** The 95 % width changes by +0.3 %, while the RMSE grows by +3.3 %. RMS z therefore increases and the coverage falls slightly at every level on the test days.
- **Calibration days.** There B's σ was slightly too large (RMS z 0.983, underconfident), and L18's larger errors move RMS z to 0.999. This is an accident of B's starting point, not better calibrated uncertainty: NLPD and CRPS are still significantly worse.

**Day-block bootstrap (L18 − B).** Paired; observed difference [95 % percentile interval] from 2000 resamples of days (seed 20261208). Positive means L18 is worse, except for the Spearman row.

| day set | quantity | all 43 buses | 30 unmeasured buses | 13 measured buses |
|:--|--:|--:|--:|--:|
| 15 calibration days | relative RMSE change (%) | +4.63 [+2.09, +7.04] | +4.36 [+1.95, +6.68] | +5.20 [+2.38, +7.70] |
| 15 calibration days | relative MAE change (%) | +2.58 [+1.09, +4.27] | +2.53 [+1.04, +4.29] | +2.69 [+1.21, +4.40] |
| 15 calibration days | Δ NLPD (nats) | +0.0220 [+0.0112, +0.0331] | +0.0210 [+0.0104, +0.0321] | +0.0243 [+0.0124, +0.0361] |
| 15 calibration days | Δ CRPS (1e-4 p.u.) | +0.0573 [+0.0272, +0.0905] | +0.0549 [+0.0255, +0.0878] | +0.0627 [+0.0306, +0.0987] |
| 15 calibration days | Δ \|log RMS z\| | -0.0160 [-0.0250, +0.0215] | -0.0146 [-0.0243, +0.0195] | -0.0017 [-0.0264, +0.0266] |
| 15 calibration days | Δ \|cov95 − 0.95\| (pp) | -0.35 [-0.59, +0.57] | -0.33 [-0.57, +0.52] | -0.27 [-0.59, +0.72] |
| 15 calibration days | Δ MACE (pp) | -0.33 [-0.65, +0.06] | -0.33 [-0.68, +0.05] | -0.32 [-0.60, +0.23] |
| 15 calibration days | Δ bus-median Spearman(σ, \|e\|) | +0.0189 [-0.0044, +0.0433] | +0.0188 [-0.0047, +0.0437] | +0.0189 [-0.0031, +0.0450] |
| 61 test days | relative RMSE change (%) | +3.30 [+1.72, +4.96] | +3.04 [+1.62, +4.56] | +3.85 [+1.92, +5.81] |
| 61 test days | relative MAE change (%) | +2.05 [+1.16, +2.96] | +1.99 [+1.15, +2.86] | +2.18 [+1.19, +3.18] |
| 61 test days | Δ NLPD (nats) | +0.0166 [+0.0081, +0.0254] | +0.0157 [+0.0076, +0.0240] | +0.0189 [+0.0091, +0.0289] |
| 61 test days | Δ CRPS (1e-4 p.u.) | +0.0461 [+0.0257, +0.0669] | +0.0437 [+0.0245, +0.0628] | +0.0516 [+0.0276, +0.0761] |
| 61 test days | Δ \|log RMS z\| | +0.0110 [+0.0041, +0.0181] | +0.0097 [+0.0032, +0.0165] | +0.0138 [+0.0061, +0.0215] |
| 61 test days | Δ \|cov95 − 0.95\| (pp) | +0.35 [+0.18, +0.51] | +0.31 [+0.14, +0.46] | +0.45 [+0.24, +0.64] |
| 61 test days | Δ MACE (pp) | -0.00 [-0.21, +0.23] | -0.01 [-0.22, +0.15] | +0.02 [-0.13, +0.36] |
| 61 test days | Δ bus-median Spearman(σ, \|e\|) | +0.0267 [+0.0161, +0.0411] | +0.0289 [+0.0165, +0.0422] | +0.0258 [+0.0162, +0.0401] |

![bootstrap differences](figures/bootstrap_differences.png)

![reliability](figures/reliability.png)

### 3.2 Latent versus residual (White Noise) variance

σ² = v_lat + w_i. Only v_lat can vary with the input. Variances are in 1e-8 p.u.². The latent share is mean(v_lat)/mean(σ²); the median and p95 are taken over all timesteps and buses of v_lat/σ².

| day set | buses | model | mean v_lat | mean w_i | mean σ² | latent share | median v_lat/σ² | p95 v_lat/σ² |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | all 43 | B | 1.124 | 13.394 | 14.518 | 7.7 % | 5.0 % | 19.4 % |
| 15 calibration days | all 43 | L18 | 2.059 | 12.652 | 14.711 | 14.0 % | 8.7 % | 32.8 % |
| 15 calibration days | 30 unmeasured | B | 1.082 | 13.137 | 14.219 | 7.6 % | 5.0 % | 19.1 % |
| 15 calibration days | 30 unmeasured | L18 | 1.981 | 12.453 | 14.434 | 13.7 % | 8.6 % | 32.5 % |
| 15 calibration days | 13 measured | B | 1.219 | 13.988 | 15.207 | 8.0 % | 5.2 % | 19.8 % |
| 15 calibration days | 13 measured | L18 | 2.239 | 13.111 | 15.350 | 14.6 % | 9.0 % | 33.5 % |
| 61 test days | all 43 | B | 1.028 | 13.394 | 14.422 | 7.1 % | 4.7 % | 17.0 % |
| 61 test days | all 43 | L18 | 1.867 | 12.652 | 14.519 | 12.9 % | 8.2 % | 29.1 % |
| 61 test days | 30 unmeasured | B | 0.990 | 13.137 | 14.127 | 7.0 % | 4.7 % | 16.8 % |
| 61 test days | 30 unmeasured | L18 | 1.797 | 12.453 | 14.250 | 12.6 % | 8.1 % | 28.8 % |
| 61 test days | 13 measured | B | 1.114 | 13.988 | 15.102 | 7.4 % | 4.8 % | 17.5 % |
| 61 test days | 13 measured | L18 | 2.030 | 13.111 | 15.141 | 13.4 % | 8.4 % | 30.0 % |

Test days:

- **Mean latent variance:** ×1.82.
- **Mean White Noise variance:** ×0.945.
- **Total:** ×1.007.

With a shorter ℓ, a held-out input is less correlated with the training inputs, so less latent variance is explained away. The lower w_i almost exactly offsets this increase. As a result, the predictive uncertainty is redistributed towards the input-dependent part rather than increased. The White Noise still dominates σ² in both models.

![variance components](figures/variance_components.png)

### 3.3 Per-bus and daily calibration; measured versus unmeasured buses

Bus columns summarize the per-bus metrics. Day columns summarize the daily metrics of each scope. "days in band" is the share of days with RMS z in [0.8, 1.25]. The last two columns give the across-day Spearman correlation between daily RMS σ and daily RMSE: pooled over the scope, and as the median over buses.

| day set | buses | model | bus mean abs log RMS z | bus RMS z range | bus mean abs cov95 error | bus cov95 range | day mean abs log RMS z | days in band | day RMS z range | min daily cov95 | day ρ(RMS σ, RMSE) | bus-median day ρ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | all 43 | B | 0.0551 | 0.917–1.092 | 1.41 % | 92.4–97.1 % | 0.1097 | 86.7 % | 0.789–1.275 | 90.1 % | 0.071 | -0.264 |
| 15 calibration days | all 43 | L18 | 0.0559 | 0.929–1.138 | 1.33 % | 91.5–96.8 % | 0.1122 | 93.3 % | 0.805–1.270 | 89.4 % | 0.225 | -0.089 |
| 15 calibration days | 30 unmeasured | B | 0.0527 | 0.917–1.091 | 1.38 % | 92.5–97.0 % | 0.1089 | 86.7 % | 0.788–1.282 | 90.0 % | 0.029 | -0.241 |
| 15 calibration days | 30 unmeasured | L18 | 0.0517 | 0.929–1.136 | 1.28 % | 91.5–96.8 % | 0.1109 | 93.3 % | 0.804–1.275 | 89.4 % | 0.261 | -0.089 |
| 15 calibration days | 13 measured | B | 0.0607 | 0.925–1.092 | 1.47 % | 92.4–97.1 % | 0.1108 | 86.7 % | 0.794–1.258 | 90.2 % | 0.121 | -0.264 |
| 15 calibration days | 13 measured | L18 | 0.0658 | 0.935–1.138 | 1.44 % | 91.5–96.7 % | 0.1150 | 93.3 % | 0.807–1.258 | 89.4 % | 0.318 | -0.075 |
| 61 test days | all 43 | B | 0.0729 | 1.026–1.122 | 1.23 % | 92.0–94.9 % | 0.1493 | 77.0 % | 0.712–1.726 | 81.0 % | 0.256 | 0.153 |
| 61 test days | all 43 | L18 | 0.0833 | 1.034–1.163 | 1.58 % | 91.1–94.8 % | 0.1449 | 73.8 % | 0.727–1.690 | 80.4 % | 0.379 | 0.256 |
| 61 test days | 30 unmeasured | B | 0.0712 | 1.026–1.122 | 1.13 % | 92.0–94.9 % | 0.1541 | 78.7 % | 0.711–1.734 | 80.4 % | 0.259 | 0.154 |
| 61 test days | 30 unmeasured | L18 | 0.0805 | 1.034–1.162 | 1.44 % | 91.1–94.8 % | 0.1485 | 75.4 % | 0.725–1.697 | 79.9 % | 0.396 | 0.255 |
| 61 test days | 13 measured | B | 0.0767 | 1.042–1.122 | 1.46 % | 92.1–94.6 % | 0.1393 | 80.3 % | 0.713–1.708 | 81.8 % | 0.246 | 0.149 |
| 61 test days | 13 measured | L18 | 0.0898 | 1.048–1.163 | 1.90 % | 91.2–94.3 % | 0.1369 | 78.7 % | 0.732–1.673 | 81.3 % | 0.337 | 0.265 |

Number of buses on which L18 is better than B:

| day set | buses | lower RMSE | lower NLPD | lower CRPS | RMS z closer to 1 | cov95 closer to 95 % | higher Spearman(σ, abs e) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | all 43 | 0/43 | 0/43 | 0/43 | 33/43 | 29/43 | 43/43 |
| 15 calibration days | 30 unmeasured | 0/30 | 0/30 | 0/30 | 24/30 | 21/30 | 30/30 |
| 15 calibration days | 13 measured | 0/13 | 0/13 | 0/13 | 9/13 | 8/13 | 13/13 |
| 61 test days | all 43 | 0/43 | 0/43 | 0/43 | 0/43 | 0/43 | 43/43 |
| 61 test days | 30 unmeasured | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 30/30 |
| 61 test days | 13 measured | 0/13 | 0/13 | 0/13 | 0/13 | 0/13 | 13/13 |

- **Where the loss is.** It is not uniform. The nine buses with the largest relative RMSE increase on the test days are 35, 36, 37, 38, 39, 40, 41, 42, 43 (+3.5 to +5.3 %; median over all buses +2.5 %). 8 of them are among the nine buses with the largest White Noise variance (bus-level Spearman between the RMSE increase and B's w_i: 0.38).
- **Calibration on those buses.** There B is already overconfident (test RMS z ≥ 1.083), and L18 more so.
- **Measured versus unmeasured.** Both groups change in the same direction and by a similar amount. The test-day RMSE increase is +3.0 % at unmeasured and +3.8 % at measured buses. The Spearman gain is +0.029 and +0.026.
- **Across days.** The daily RMS σ of L18 follows the daily RMSE more closely (ρ in the last two columns). However, on the test days L18's daily RMS σ spans only a factor 1.12 (max/min), while its daily RMSE spans a factor 2.75 (figure below).

![bus calibration](figures/bus_calibration.png)

![daily calibration](figures/daily_calibration.png)

### 3.4 Temporal uncertainty variability

These quantities are computed per bus over all timesteps of the day set; the table gives medians over buses.

| day set | buses | model | median σ CV | median σ p95/p5 | median Spearman(σ, abs e) | Spearman range | buses with ρ > 0 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | all 43 | B | 5.5 % | 1.100 | 0.1056 | 0.074–0.173 | 43/43 |
| 15 calibration days | all 43 | L18 | 9.7 % | 1.197 | 0.1246 | 0.104–0.203 | 43/43 |
| 15 calibration days | 30 unmeasured | B | 5.4 % | 1.099 | 0.1057 | 0.075–0.173 | 30/30 |
| 15 calibration days | 30 unmeasured | L18 | 9.6 % | 1.197 | 0.1246 | 0.104–0.203 | 30/30 |
| 15 calibration days | 13 measured | B | 5.5 % | 1.100 | 0.1056 | 0.074–0.151 | 13/13 |
| 15 calibration days | 13 measured | L18 | 9.7 % | 1.198 | 0.1245 | 0.104–0.196 | 13/13 |
| 61 test days | all 43 | B | 5.0 % | 1.087 | 0.0502 | 0.032–0.177 | 43/43 |
| 61 test days | all 43 | L18 | 8.9 % | 1.166 | 0.0769 | 0.058–0.216 | 43/43 |
| 61 test days | 30 unmeasured | B | 5.0 % | 1.087 | 0.0477 | 0.032–0.177 | 30/30 |
| 61 test days | 30 unmeasured | L18 | 8.9 % | 1.165 | 0.0765 | 0.058–0.216 | 30/30 |
| 61 test days | 13 measured | B | 5.1 % | 1.088 | 0.0525 | 0.038–0.171 | 13/13 |
| 61 test days | 13 measured | L18 | 8.9 % | 1.166 | 0.0783 | 0.068–0.209 | 13/13 |

![temporal uncertainty](figures/temporal_uncertainty.png)

### 3.5 Calibration curves

The curves bin σ into deciles, pooled over buses or within each bus, and compare the RMS σ of each decile with its RMSE.

- **Pooled curves** mostly separate buses, because the White Noise level differs between buses.
- **Within-bus curves** isolate the input dependence.

ENCE is the mean |RMS σ − RMSE| / RMS σ over the bins (Levi et al. 2022).

| day set | curve | model | ENCE | per-bus mean ENCE | RMS σ top/bottom decile | RMSE top/bottom decile | RMSE/RMS σ range over bins |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | pooled | B | 0.0533 | – | 2.762 | 3.449 | 0.924–1.157 |
| 15 calibration days | pooled | L18 | 0.0673 | – | 2.791 | 3.875 | 0.921–1.282 |
| 15 calibration days | within bus | B | 0.0854 | 0.0972 | 1.141 | 1.735 | 0.839–1.275 |
| 15 calibration days | within bus | L18 | 0.1080 | 0.0951 | 1.276 | 2.228 | 0.810–1.414 |
| 61 test days | pooled | B | 0.0763 | – | 2.757 | 3.147 | 1.036–1.187 |
| 61 test days | pooled | L18 | 0.0910 | – | 2.769 | 3.432 | 1.034–1.285 |
| 61 test days | within bus | B | 0.1067 | 0.0964 | 1.127 | 1.644 | 0.952–1.395 |
| 61 test days | within bus | L18 | 0.1217 | 0.1054 | 1.249 | 1.927 | 0.949–1.479 |

- **Ranking improves.** On the test days, within buses, the realized RMSE ratio between the top and bottom σ deciles is 1.93 for L18 against 1.64 for B.
- **The predicted contrast stays much smaller than the realized one** for both models: 1.25 for L18 and 1.13 for B.
- **ENCE worsens.** On the test days the pooled ENCE goes from 0.0763 to 0.0910, the within-bus ENCE from 0.1067 to 0.1217 and the per-bus mean from 0.0964 to 0.1054. L18's worst within-bus decile has RMSE/RMS σ = 1.48, against 1.40 for B. On the calibration days the per-bus mean ENCE is 0.0972 for B and 0.0951 for L18; the pooled and within-bus ENCE are worse for L18.

![calibration curves](figures/calibration_curves.png)

### 3.6 Matched predictions

**Pairs.** For each bus, all pairs of predictions whose means differ by at most δ_i; each model pairs its own means. Within a pair, "high" is the member with the larger σ.

**Quantities:**

- s = √(Σσ_high²/Σσ_low²), the predicted increase of RMS uncertainty;
- r = √(Σe_high²/Σe_low²), the realized increase of RMSE;
- concordance P(|e_high| > |e_low|), with ties counted as ½;
- log r / log s, where 1 means the predicted increase is realized in full.

All buses, all pairs:

| day set | σ-ratio stratum | B pairs | B s | B r | B conc. | B log r/log s | L18 pairs | L18 s | L18 r | L18 conc. | L18 log r/log s |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 15 calibration days | overall | 419,249 | 1.021 | 1.011 | 0.5077 | 0.52 | 423,493 | 1.044 | 1.036 | 0.5106 | 0.82 |
| 15 calibration days | [1, 1.1) | 407,544 | 1.017 | 1.010 | 0.5077 | 0.61 | 380,758 | 1.026 | 1.013 | 0.5040 | 0.52 |
| 15 calibration days | [1.1, 1.25) | 10,946 | 1.137 | 0.909 | 0.4841 | -0.75 | 36,817 | 1.150 | 1.155 | 0.5678 | 1.03 |
| 15 calibration days | [1.25, 1.5) | 530 | 1.381 | 1.882 | 0.8547 | 1.96 | 5,034 | 1.316 | 1.067 | 0.5217 | 0.24 |
| 15 calibration days | [1.5, 2) | 229 | 1.617 | 1.343 | 0.6812 | 0.61 | 619 | 1.744 | 1.751 | 0.9015 | 1.01 |
| 15 calibration days | [2, ∞) | 0 | – | – | – | – | 265 | 2.169 | 2.256 | 0.8075 | 1.05 |
| 61 test days | overall | 7,199,806 | 1.020 | 1.037 | 0.4998 | 1.79 | 7,246,045 | 1.041 | 1.050 | 0.5037 | 1.20 |
| 61 test days | [1, 1.1) | 7,038,200 | 1.015 | 1.031 | 0.4981 | 2.09 | 6,741,188 | 1.024 | 1.028 | 0.4991 | 1.17 |
| 61 test days | [1.1, 1.25) | 127,295 | 1.142 | 1.129 | 0.5451 | 0.91 | 403,390 | 1.151 | 1.157 | 0.5417 | 1.04 |
| 61 test days | [1.25, 1.5) | 23,365 | 1.342 | 1.464 | 0.7106 | 1.30 | 70,333 | 1.333 | 1.349 | 0.6227 | 1.04 |
| 61 test days | [1.5, 2) | 9,581 | 1.619 | 1.495 | 0.6349 | 0.84 | 23,993 | 1.697 | 1.844 | 0.7627 | 1.16 |
| 61 test days | [2, ∞) | 1,365 | 2.140 | 1.574 | 0.4689 | 0.60 | 7,141 | 2.335 | 2.034 | 0.6845 | 0.84 |

Bus-median version and sensitivity to pairs from different days only:

| day set | model | bus-median concordance | bus-median s | bus-median r | cross-day concordance | cross-day log r/log s |
|:--|--:|--:|--:|--:|--:|--:|
| 15 calibration days | B | 0.5064 | 1.0228 | 0.9911 | 0.5073 | 0.59 |
| 15 calibration days | L18 | 0.5057 | 1.0466 | 1.0128 | 0.5105 | 0.78 |
| 61 test days | B | 0.4960 | 1.0208 | 1.0095 | 0.4999 | 1.79 |
| 61 test days | L18 | 0.5003 | 1.0423 | 1.0227 | 0.5037 | 1.20 |

- **Bulk of the pairs.** Most pairs have nearly equal σ (σ ratio below 1.1). In that bulk neither model ranks errors better than chance: overall concordance on the test days is 0.4998 for B and 0.5037 for L18.
- **Strata with a σ ratio of 1.25 or more.** L18 places more pairs here: 1.4 % of its test pairs against 0.5 % for B. There its predicted increases are close to the realized ones (log r/log s 0.84–1.16). Its concordance in the [2, ∞) stratum is 0.68, against 0.47 for B.
- **Overall ratio.** For all pairs it is 1.20 for L18 and 1.79 for B. B's value is above 1 because its realized error increase exceeds its very small predicted increase (s = 1.020).
- **Stability.** With log s that close to 0, the overall ratio is numerically unstable. That is why the strata are the more informative view.

![matched pairs](figures/matched_pairs.png)

### 3.7 Representative days

The test days with the lowest, median and highest daily mean of the summed noisy measured P, at buses 39, 29 and 40. These are B's unmeasured buses with the largest and smallest development RMSE and its measured bus with the largest. Per day and bus: the RMSE, the RMS σ, the max/min ratio of σ over the day, and the Spearman correlation of σ with |e| over the 96 timesteps.

| day | bus | B RMSE | B RMS σ | B σ max/min | B ρ(σ, abs e) | L18 RMSE | L18 RMS σ | L18 σ max/min | L18 ρ(σ, abs e) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 37 (min load) | 39 (unmeasured) | 7.37 | 6.27 | 2.20 | 0.29 | 9.58 | 6.47 | 2.89 | 0.40 |
| 37 (min load) | 29 (unmeasured) | 1.69 | 2.23 | 2.24 | 0.14 | 2.16 | 2.35 | 2.92 | 0.30 |
| 37 (min load) | 40 (measured) | 7.37 | 6.28 | 2.26 | 0.29 | 9.73 | 6.51 | 3.00 | 0.40 |
| 345 (median load) | 39 (unmeasured) | 7.84 | 6.04 | 2.22 | 0.10 | 7.90 | 6.04 | 2.95 | 0.14 |
| 345 (median load) | 29 (unmeasured) | 3.42 | 2.15 | 2.26 | 0.11 | 3.40 | 2.19 | 2.98 | 0.12 |
| 345 (median load) | 40 (measured) | 7.85 | 6.04 | 2.28 | 0.11 | 7.91 | 6.05 | 3.07 | 0.15 |
| 12 (max load) | 39 (unmeasured) | 6.07 | 6.09 | 1.61 | 0.34 | 7.33 | 6.14 | 2.09 | 0.48 |
| 12 (max load) | 29 (unmeasured) | 1.70 | 2.17 | 1.63 | -0.01 | 1.88 | 2.23 | 2.11 | 0.10 |
| 12 (max load) | 40 (measured) | 6.11 | 6.10 | 1.64 | 0.35 | 7.35 | 6.16 | 2.16 | 0.49 |

Within a day both σ curves are flat for most of the day and rise together at the same few timesteps. L18's excursions are larger.

- **Where the large errors are.** They cluster in a few periods, for example around noon on day 37 and in the morning on day 12. There σ rises only to a fraction of |e|, for both models.
- **Means.** The L18 mean follows the B mean closely and is visibly worse at some of these peaks.

![test day 37](figures/representative_day_37.png)

![test day 345](figures/representative_day_345.png)

![test day 12](figures/representative_day_12.png)


## 4. Pre-registered reading criteria

| day set | (a) accuracy not sacrificed | (b) probabilistic quality not sacrificed | (c) more informative uncertainty | conclusion |
|:--|--:|--:|--:|--:|
| 15 calibration days | upper 95 % bound +7.04 % (margin +2 %): **not met** | NLPD: entirely above 0; CRPS: entirely above 0; \|log RMS z\|: not entirely above 0 → **not met** | Spearman +0.0189 [-0.0044, +0.0433]: **not met**; concordance 0.5106 vs 0.5077: met; log r/log s 0.82 vs 0.52: met → **not met** | **not supported** |
| 61 test days | upper 95 % bound +4.96 % (margin +2 %): **not met** | NLPD: entirely above 0; CRPS: entirely above 0; \|log RMS z\|: entirely above 0 → **not met** | Spearman +0.0267 [+0.0161, +0.0411]: met; concordance 0.5037 vs 0.4998: met; log r/log s 1.20 vs 1.79: **not met** → **not met** | **not supported** |

**Verdict on the primary set (61 test days, all buses):**

- **(a) and (b): not met.** The RMSE increase is significant: its interval excludes 0 and exceeds the margin. NLPD, CRPS and |log RMS z| are significantly worse.
- **(c): not met.** Its first two parts are met: the Spearman gain is significant, and the concordance is higher, though only in the third decimal. The third part, "log r/log s not lower than B's", is not met as written.

Post hoc, a caveat about that third part (it does not change the verdict):

- The value 1 is the ideal. B's ratio lies above 1 and L18's lies closer to 1, so read as "closer to 1" the part would be met.
- The protocol fixed the rule "not lower", and the rule is reported as fixed.
- The conclusion fails on (a) and (b) whichever reading is used.

## 5. Discussion

**What the constraint does.** With ℓ fixed at the bound, the optimizer has two ways to accommodate the shorter correlation scale: inflate the White Noise or reshape the signal prior. It reshapes the signal prior.

- c falls from 9.24 to 1.77, while the prior slope scale c/ℓ² changes much less (×0.81).
- w_i falls by a few percent.
- The resulting prior has more effective degrees of freedom. The posterior mean can bend at a smaller input distance, which the training LML penalizes.

**What it does to the uncertainty.** The posterior latent variance at a new input grows when that input is farther from the training inputs on the scale ℓ. With ℓ halved, the same test input is effectively twice as far away.

- The mean latent variance therefore rises by a factor 1.82 on the test days.
- It also varies more between operating points that lie close to the training data and those that do not, which is the input dependence the experiment looked for.
- The lower w_i offsets the larger latent variance, so the mean σ² changes by only +0.7 %.
- The input-dependent part is still a small share of σ², so σ remains nearly constant over time.

**Why that is not enough.** The large errors of this estimator occur at a few timesteps (section 3.7). They are much larger than any σ either model predicts there.

- A stationary RBF kernel with a single length scale has only one mechanism for larger σ: distance from the training inputs.
- By the kernel's own measure of distance, the latent variance, these timesteps are not much farther from the training inputs than ordinary ones. σ therefore cannot react to them in proportion.
- Shortening ℓ amplifies the distance signal that exists. It does not create one that tracks the error, and it costs mean accuracy because the posterior mean becomes less smooth than the data support.

**Bottom line.** In this setting the unconstrained LML optimum (ℓ ≈ 37) is not an artefact that hides useful input-dependent uncertainty. Moving away from it trades accuracy for a small, partly informative increase in σ variability, and the probabilistic scores get worse. Input-dependent uncertainty that tracks the error would need a model of where the residual variance comes from, rather than a shorter length scale of the same stationary kernel. This experiment does not test any such model.

## 6. Limitations and deviations

- **Exploratory.** One bound value, one season, one network, one training set of 15 days and a single optimizer start. Because the bound is active, the result describes ℓ = 18 only; it says nothing about values between 18 and 37.
- **Anticipated calibration-day results.** Before the protocol, an exploratory profile-likelihood script evaluated ℓ = 18 on the calibration days (disclosed in the protocol). This experiment's calibration-day RMSE increase agrees with that analysis. The test days had been examined before for Model B in earlier experiments, but no constrained model had been evaluated on them.
- **Order of work.** The metric code was committed before the evaluation was run. The evaluation stage was first run without the presentation step. The figure and report code was then written after the metrics had been seen. It reads only the exported files and changes no metric, but the choice of figures, their layout and the wording of this report were made with the results known.
- **Criterion (c), third part.** As discussed in section 4, "not lower than B's" was a poorly chosen direction for a ratio whose ideal is 1. It is reported as written.
- **LML decomposition.** With free c and w_i, the data-fit term is fixed at −nT/2 at any interior optimum (section 2). The decomposition the protocol asked for therefore does not separate fit from complexity. It is reported in full, and the interpretation relies on the spectrum and the effective degrees of freedom instead.
- **Uncertainty of the estimates.**
  - The bootstrap resamples whole days, which keeps the within-day dependence, but 15 calibration days give wide intervals.
  - The matched-pair statistics and calibration-curve summaries have no intervals, because the protocol did not require them.
  - The strata with a σ ratio of 2 or more hold few pairs, especially for B.
- **Figures added beyond the protocol:** training diagnostics, variance components, reliability and the bootstrap forest plot. They are descriptive and change no criterion.

## 7. Files and reproduction

All paths are relative to `results/lengthscale_upper_bound_18/winter/`:

- `checkpoints/voltage_gp1_15days_ls18_{shared,per_output}.pth`: the L18 checkpoints.
- `inputs/`:
  - B's copied checkpoints;
  - B's extracted calibration-day and test-day predictions (`model_b_*.npz`);
  - the source frozen record, provenance and the test-day load statistic.
- `models/`: hyperparameters, per-bus training diagnostics, the shared stage and the optimizer trace.
- `frozen_record.json`: the training-stage record written before evaluation (protocol hash, checkpoint hashes, diagnostics).
- `predictions/l18_{calibration,test}.npz`: y, mean, predictive and latent variance, and w_i in p.u.².
- `metrics/{calibration,test}_days/*.csv`: all evaluation tables.
- `metrics/runtime.json`: runtimes.
- `validation/`: the consistency checks.
- `figures/*.png`: the figures shown above.
- `manifest.json`: the file list, versions and git state.

Runtime on a 4-vCPU cloud container, CPU only, float64:

- shared-noise fit 9.5 s;
- per-output fit 5.2 s;
- L18 prediction 0.45 s for both day sets;
- the evaluation stage 162 s in total, mostly the matched-pair analysis.

Reproduction, from the repository root, with the project environment:

```bash
PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage train
PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage evaluate
PYTHONPATH=src python scripts/run_lengthscale_bound_experiment.py --stage report
PYTHONPATH=src python -m pytest tests/test_lengthscale_bound.py
```

`--stage train` overwrites the L18 checkpoints and the frozen record. `--stage report` rebuilds only the figures and this report.

## References

- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
- Levi, D., Gispan, L., Giladi, N., & Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in regression tasks. *Sensors*, 22(15), 5540.
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. §5.4.1 (marginal likelihood and Occam's razor), §9.4 (derivative observations).
