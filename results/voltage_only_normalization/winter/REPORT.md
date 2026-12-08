# Voltage-only GPR and normalization ablation (winter |V|)

Diagnostic ablation on branch `experiment/voltage-only-normalization`. It answers why the voltage GPR's uncertainty varies little across time and buses by comparing five models:

- the reused Model A (P, Q, V inputs);
- four voltage-only models that differ only in input scaling (standardized or raw p.u.) and output scaling (standardized or mean-centred).

Day sets:

- 15 calibration days: primary;
- 61 test days: exploratory.

Protocol: [PROTOCOL.md](../PROTOCOL.md). All predictions and metrics are in physical p.u. units.

## Summary

### Comparative summary (15 calibration days, primary; all 43 buses; all quantities in p.u. after back-transformation)

Accuracy, probabilistic scores and training evidence:

| model | inputs | input scaling | output scaling | ℓ / median distance | LML_pu − A (nats) | RMSE (1e-4 p.u.) | MAE (1e-4 p.u.) | NLPD | CRPS (1e-4 p.u.) | coverage 95 % | width 95 % (1e-4 p.u.) | RMS z | RMS σ (1e-4 p.u.) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | P, Q, V | standardized | standardized | 4.95 | +0 | 3.902 | 2.770 | -6.559 | 1.996 | 95.6 % | 14.29 | 0.983 | 3.810 |
| B | V only | standardized | standardized | 3.59 | -30,171 | 6.165 | 4.659 | -6.050 | 3.312 | 95.4 % | 23.46 | 0.978 | 6.165 |
| C | V only | raw p.u. | standardized | 3.42 | -29,996 | 6.157 | 4.652 | -6.051 | 3.310 | 95.2 % | 23.40 | 0.980 | 6.145 |
| D | V only | standardized | mean-centred | 3.84 | -30,284 | 6.168 | 4.658 | -6.050 | 3.313 | 95.3 % | 23.48 | 0.978 | 6.169 |
| E | V only | raw p.u. | mean-centred | 3.70 | -30,099 | 6.179 | 4.662 | -6.050 | 3.316 | 95.2 % | 23.43 | 0.980 | 6.155 |

Structure of the predictive uncertainty (temporal and spatial sensitivity, error discrimination):

| model | latent share of σ² | σ CV (bus median) | σ p95/p5 (bus median) | Spearman(σ, abs. e) (bus median) | temporal C (bus median) | pooled Spearman | cross-bus C | spatial Spearman RMS σ_i vs RMSE_i | unmeasured/measured: RMS σ / RMSE | matched concordance | matched log r / log s |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 7.7 % | 5.45 % | 1.100 | 0.106 | 0.535 | 0.317 | 0.706 | 1.000 | 0.967 / 0.947 | 0.5077 | 0.52 |
| B | 3.2 % | 1.55 % | 1.037 | 0.026 | 0.509 | 0.261 | 0.646 | 0.990 | 0.930 / 0.911 | 0.5088 | 3.37 |
| C | 3.5 % | 1.92 % | 1.040 | 0.035 | 0.512 | 0.260 | 0.644 | 0.990 | 0.931 / 0.913 | 0.5095 | 3.33 |
| D | 3.0 % | 1.59 % | 1.039 | 0.026 | 0.509 | 0.264 | 0.647 | 0.990 | 0.929 / 0.911 | 0.5075 | 3.34 |
| E | 3.1 % | 1.87 % | 1.039 | 0.033 | 0.511 | 0.266 | 0.647 | 0.990 | 0.930 / 0.910 | 0.5083 | 3.69 |

Notes on the columns:

- ℓ / median distance is the learned length scale divided by the median pairwise distance of the training inputs in the model's own input space. It is the scale-free way to compare length scales across input spaces.
- LML_pu is the training LML of the same p.u. targets (the output-scaling Jacobian included).
- σ CV and p95/p5 are computed over time at each bus.
- Temporal C is the pairwise ranking accuracy over the time steps of one bus; 0.5 means no discrimination.
- Cross-bus C is the same accuracy over the buses at one time step, averaged over time.
- Matched pairs are predictions with |Δμ| ≤ δ_i at the same bus.

### Main findings

1. **The uncertainty is dominated by the bus-specific White Noise in every configuration.** The latent (input-dependent) variance is 3.0 %–3.5 % of the mean predictive variance for the voltage-only models and 7.7 % for A. Because σ_i²(t) = w_i + v_i(t), with w_i constant over time, σ can vary over time by at most sqrt(1/(1 − latent share)). With the 95th-percentile latent share this bound is ×1.041–×1.045 (B–E) and ×1.114 (A). The observed bus-median σ p95/p5 ratios (1.037–1.040 and 1.100) lie close to, and below, that bound. This structure, not the input set or the scaling, limits the temporal sensitivity.
2. **Removing P and Q (B − A) does not increase the sensitivity; it reduces it.**
   - RMSE rises by +58.0 [+50.7, +65.7] % (95 % day-block interval).
   - NLPD rises by +0.508 [+0.453, +0.553].
   - The training LML_pu falls by 30,171 nats.
   - The latent variance itself barely changes (1.12 versus 1.23 × 1e-8 p.u.²). The White Noise grows ×2.75, so the latent share falls from 7.7 % to 3.2 %.
   - The median σ CV falls from 5.45 % to 1.55 %.
   - The bus-median Spearman(σ, |e|) falls by -0.080 [-0.164, -0.018], and the temporal C falls from 0.535 to 0.509. It is lower on 43 of 43 buses.

   The P and Q measurements are practically noise-free (SNR ≈ 1e4), whereas the |V| inputs have SNR 0.50–4.35. Including P and Q is therefore not a cause of the limited sensitivity.
3. **Input standardization (C − B, E − D) has a small, consistent effect.** Raw p.u. inputs keep the high-SNR buses 40–42 at their larger natural weight. Standardization raises the noise share of the expected squared input distance from 0.366 to 0.419.
   - With raw inputs, the temporal C is higher at 36 (C vs B) and 42 (E vs D) of 43 buses.
   - The median σ CV rises from 1.55 % to 1.92 % (C vs B) and from 1.59 % to 1.87 % (E vs D).
   - The bootstrap intervals of the bus-median Spearman difference include 0: C − B +0.010 [-0.004, +0.035], E − D +0.007 [-0.004, +0.033].
   - The latent SD varies more over time with raw inputs (bus-median CV 0.39 → 0.43 for C vs B and 0.39 → 0.43 for E vs D).
   - Accuracy is unaffected: RMSE changes by -0.14 [-0.61, +0.31] % (C − B) and +0.17 [-0.30, +0.60] % (E − D); NLPD by -0.0007 and +0.0004 nats.

   By the pre-specified rule, better error discrimination is **not established** on the calibration days. On the exploratory test days C − B meets the rule (finding 8).
4. **Output standardization (D − B, E − C) has no material effect.** RMSE, NLPD, coverage, RMS σ and every discrimination measure differ in the third or fourth digit. The Spearman differences are +0.000 [-0.009, +0.005] (D − B) and -0.003 [-0.010, +0.003] (E − C). Mean centring changes how the prior amplitude c_pu,i is allocated across buses. However, the latent term carries only about 3 % of the variance, and the per-bus White Noise w_i,pu is free in both scalings and ends up almost identical. Spatial sensitivity is therefore unchanged: in all five models RMS σ_i ranks the per-bus RMSE almost perfectly (spatial Spearman 0.990–1.000), because w_i is learned per bus.
5. **Interaction between input and output scaling: small, and visible only in accuracy.**
   - Output scaling, 15 calibration days: mean centring changes RMSE by +0.36 [+0.06, +0.74] % with raw inputs and +0.05 [-0.16, +0.27] % with standardized inputs (overlapping intervals). The temporal C is higher with centred outputs at 8/43 (raw inputs) and 16/43 (standardized inputs) buses.
   - Output scaling, 61 test days: mean centring changes RMSE by +0.49 [+0.25, +0.75] % with raw inputs and +0.10 [-0.00, +0.22] % with standardized inputs (non-overlapping intervals). The temporal C is higher with centred outputs at 24/43 (raw inputs) and 26/43 (standardized inputs) buses.
   - Input scaling, 15 calibration days: raw inputs change RMSE by -0.14 [-0.61, +0.31] % with standardized outputs and +0.17 [-0.30, +0.60] % with centred outputs. They raise the temporal C at 36/43 and 42/43 buses, and the Spearman by +0.0098 [-0.0043, +0.0355] and +0.0068 [-0.0045, +0.0328].
   - Input scaling, 61 test days: raw inputs change RMSE by -0.07 [-0.25, +0.17] % with standardized outputs and +0.32 [+0.00, +0.70] % with centred outputs. They raise the temporal C at 39/43 and 43/43 buses, and the Spearman by +0.0095 [+0.0006, +0.0216] and +0.0088 [-0.0000, +0.0177].
   - Mean centring costs slightly more accuracy with raw inputs than with standardized inputs. Every RMSE change in the four normalization comparisons is at most 0.49 %. The discrimination effects of input scaling have the same direction under both output scalings, so no interaction in discrimination is detectable with 15 calibration days.
6. **Larger variance is not better discrimination.** No comparison meets the pre-specified criterion for better error discrimination on the calibration days:
   - B − A: worse error discrimination (mirror of the rule); RMS σ +61.8 %, σ CV 5.45 → 1.55 %.
   - C − B: more variable variances without better error discrimination; RMS σ -0.3 %, σ CV 1.55 → 1.92 %.
   - D − B: larger and more variable variances without better error discrimination; RMS σ +0.1 %, σ CV 1.55 → 1.59 %.
   - E − C: larger variances without better error discrimination; RMS σ +0.2 %, σ CV 1.92 → 1.87 %.
   - E − D: more variable variances without better error discrimination; RMS σ -0.2 %, σ CV 1.59 → 1.87 %.

   Within buses, σ varies far less than the error. For B, the top σ decile carries 1.047× the bottom decile's RMS σ but 1.36× its RMSE. Among predictions with matched means, the overall concordance is 0.508–0.510 for all five models, because almost all matched pairs differ in σ by less than 10 %. The rare B–E pairs whose σ differ by 10–25 % (0.17–0.47 % of pairs, 705–1,981 pairs) behave differently:
   - The higher-σ prediction has the larger error in 71–81 % of them.
   - Their realized RMSE ratio is 1.40–1.98, for a predicted σ ratio of 1.11–1.14.
   - When σ does move, it points the right way but understates the change in error several-fold.
   - For A, the same band holds 2.6 % of pairs with concordance 0.48.
7. **Accuracy and calibration of B–E are practically identical** (RMSE 6.157–6.179 × 1e-4 p.u., RMS z 0.978–0.980). All five models are marginally well calibrated (coverage₉₅ 95.2–95.6 %). Their limitation is the lack of input-dependence of σ, not its average level.
8. **Exploratory test days** (section 6). The directions agree with the calibration days. One comparison meets the criterion for better error discrimination there:
   - B − A: larger variances without better error discrimination. Spearman difference -0.0333 [-0.0725, +0.0008]; temporal C higher at 0/43 buses (bus median 0.5167 → 0.5057).
   - C − B: better error discrimination. Spearman difference +0.0095 [+0.0006, +0.0216]; temporal C higher at 39/43 buses (bus median 0.5057 → 0.5089).
   - D − B: larger and more variable variances without better error discrimination. Spearman difference +0.0002 [-0.0028, +0.0028]; temporal C higher at 26/43 buses (bus median 0.5057 → 0.5057).
   - E − C: larger variances without better error discrimination. Spearman difference -0.0004 [-0.0072, +0.0009]; temporal C higher at 24/43 buses (bus median 0.5089 → 0.5087).
   - E − D: more variable variances without better error discrimination. Spearman difference +0.0088 [-0.0000, +0.0177]; temporal C higher at 43/43 buses (bus median 0.5057 → 0.5087).

   The test days were examined in earlier experiments, and the raw-input gain in temporal C is about 0.003. These results therefore support the small raw-input advantage seen on the calibration days, but do not confirm it.

**Answer to the research question.** None of the candidate causes is the origin of the limited spatial and temporal uncertainty sensitivity:

- **P and Q.** Including them raises the sensitivity. With P and Q the model is more accurate and its constant White Noise is smaller, while the latent variance is about the same.
- **Input standardization.** It lowers the sensitivity slightly and consistently across buses, by upweighting noise-dominated |V| inputs. The improvement from raw inputs is not established by the pre-specified rule on the calibration days, and it is very small in absolute terms.
- **Output standardization.** It has no measurable effect, and neither has its interaction with input scaling.

The limitation is structural:

- The learned length scale is long compared with the spacing of the training inputs.
- The 1440 training rows cover the operating range densely.
- The latent (epistemic) variance is therefore small and nearly constant.
- Almost all predictive variance sits in the homoscedastic, bus-specific White Noise.
- That term captures the bus-level error scale (good spatial ranking) but cannot vary over time.

## 1. Protocol, verification and deviations

[PROTOCOL.md](../PROTOCOL.md) was committed before any of B–E was trained, together with the training-only preprocessing diagnostics. The frozen record (training stage) was committed before any of B–E predicted a calibration or test day. The evaluation stage checks the protocol hash and all checkpoint hashes.

Day sets:

- The 15 calibration days are the primary day set.
- The 61 test days were examined in earlier experiments and are reported as exploratory.

**Fixed conditions.**

- winter |V|, the 15/15/61 day split and the 13 measured buses;
- identical noise realizations (B–E use the 13 noisy |V| columns of the same input matrices);
- clean |V| targets at the 43 non-reference buses;
- the shared isotropic RBF kernel with shared c and ℓ;
- the per-bus White Noise and α = 1e-10 (internal units);
- the repository's two-stage optimization (shared-noise stage, then per-output stage warm-started from it);
- ℓ free within [1e-2, 1e3] (internal units), with no upper bound of 18.

No dataset was regenerated and no power flow was run.

**Model A** was reused without retraining from `experiment/two-stage-residual-gp` @ `57963f4`. It is the unconstrained 15-day GP1. The import verified the source hashes, split, sensors, bus order, input columns and rebuilt training rows. The checkpoint reproduced the stored calibration-day and test-day means and variances bit for bit (`validation/artifact_checks.json`).

**Validation checks of the training stage** (`validation/`):

| check | B | C | D | E |
|:--|--:|--:|--:|--:|
| scaling (bit-identical / exact common scalar) | True | True | True | True |
| literal p.u. kernel, max \|ΔK\|/c | 3.4e-15 | 3.0e-15 | 2.9e-15 | 2.7e-15 |
| literal p.u. LML, relative difference | 3.4e-14 | 1.3e-14 | 4.1e-14 | 4.6e-14 |
| literal p.u. predictions: max \|Δμ\| (p.u.), max rel. Δσ² | 9e-15, 1e-13 | 9e-15, 1e-13 | 1e-14, 7e-13 | 1e-14, 5e-13 |
| translation invariance of the raw-input kernel, max \|ΔR\| | 3e-15 | 3e-15 | 3e-15 | 3e-15 |
| jitter ×0 / ×100: max rel. σ change | 9e-11 / 9e-09 | 9e-11 / 9e-09 | 2e-10 / 2e-08 | 2e-10 / 2e-08 |
| jitter ×0 / ×100: max \|Δμ\| (p.u.) | 7e-13 / 7e-11 | 7e-13 / 7e-11 | 4e-13 / 4e-11 | 5e-13 / 5e-11 |
| checkpoint reload: identical θ and predictions | True | True | True | True |
| local restarts (ℓ ×0.25, ×0.5, ×2, ×4): max \|ΔLML\| (nats) | 4e-05 | 1e-06 | 2e-06 | 3e-06 |
| local restarts: max \|Δ log ℓ\| | 1e-05 | 8e-06 | 7e-06 | 6e-05 |

Every pre-specified threshold is met:

- the literal p.u. implementation agrees to about 1e-14;
- the jitter changes σ by less than 1e-7 relative, against a threshold of 1e-3.

The reparameterization is therefore numerically the raw p.u. and mean-centred model, and neither the jitter nor the scaling of the optimization coordinates confounds the comparison.

**Deviations from the protocol.**

1. **Supplementary optimizer-start check.**
   - What happened: the pre-specified shared-stage restarts from ℓ = 0.1 and ℓ = 10 (internal) did not reach the default-start optimum. Their LML was 73,534–74,950 nats lower.
   - Start ℓ = 0.1: this is below the nearest-neighbour distance of the training inputs (≈ 1.7). All RBF correlations between training rows vanish and ∂LML/∂log ℓ is numerically 0, so L-BFGS-B stops in a white-noise solution.
   - Start ℓ = 10: the first L-BFGS-B step (gradient norm ~1e6 at w = 1e-3) jumps to the corner ℓ = 0.01 of the box and stalls in the same flat region.
   - Consequence: no restart had a higher LML, so none is flagged, but the check could not test for other optima.
   - Supplementary check: the per-output stage was restarted from each fitted optimum with ℓ multiplied by 0.25, 0.5, 2 and 4. All 16 restarts returned to the same optimum (table above).
   - Timing: the check was decided and run after the training stage and before any prediction of B–E. It selects nothing (`validation/local_restart_check.csv`).
2. No other deviation. The reported models are the default-start fits, as pre-specified.

## 2. Preprocessing diagnostics (training rows only, before any fit)

Files: `preprocessing/`. Noise is the noisy measurement minus the clean power-flow value at the same measured bus. SNR = var(clean) / var(noise).

| \|V\| input bus | s_d (1e-4 p.u.) | SD clean | SD noise | SNR | noise share of var | share of E d², raw | share of E d², standardized | standardization weight factor S_x²/s_d² |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 23.62 | 16.37 | 17.37 | 0.89 | 54.1 % | 5.4 % | 7.7 % | 1.42 |
| 3 | 24.55 | 17.04 | 16.65 | 1.05 | 46.0 % | 5.8 % | 7.7 % | 1.32 |
| 8 | 21.68 | 13.89 | 16.77 | 0.69 | 59.8 % | 4.6 % | 7.7 % | 1.69 |
| 15 | 21.31 | 12.19 | 17.24 | 0.50 | 65.4 % | 4.4 % | 7.7 % | 1.75 |
| 22 | 27.10 | 21.68 | 17.40 | 1.55 | 41.2 % | 7.1 % | 7.7 % | 1.08 |
| 25 | 27.70 | 21.79 | 17.01 | 1.64 | 37.7 % | 7.4 % | 7.7 % | 1.03 |
| 27 | 27.67 | 21.26 | 17.32 | 1.51 | 39.2 % | 7.4 % | 7.7 % | 1.04 |
| 31 | 27.41 | 21.11 | 17.18 | 1.51 | 39.3 % | 7.3 % | 7.7 % | 1.06 |
| 32 | 22.50 | 14.75 | 16.83 | 0.77 | 55.9 % | 4.9 % | 7.7 % | 1.57 |
| 35 | 26.45 | 20.28 | 17.02 | 1.42 | 41.4 % | 6.8 % | 7.7 % | 1.13 |
| 40 | 38.82 | 35.05 | 16.80 | 4.35 | 18.7 % | 14.6 % | 7.7 % | 0.53 |
| 41 | 35.38 | 30.89 | 17.18 | 3.23 | 23.6 % | 12.1 % | 7.7 % | 0.63 |
| 42 | 35.15 | 31.21 | 16.76 | 3.47 | 22.7 % | 12.0 % | 7.7 % | 0.64 |

- **Measurement noise is comparable to the signal.** The |V| noise SD is ≈ 17.0 × 1e-4 p.u. at every bus, and the clean |V| SD is 12.2–35.1 × 1e-4 p.u.
  - SNR is 0.50–4.35.
  - 4 of 13 inputs carry more noise variance than signal variance.
  - Only buses 40–42 (feeder ends) have SNR > 3.
- **P and Q (Model A only) are practically noise-free.** Median SNR 38,049 (P) and 17,546 (Q).
- **Standardization increases the influence of noise-dominated inputs.**
  - It multiplies feature d's weight in the squared distance by S_x²/s_d², from 0.53 (bus 40) to 1.75 (bus 15).
  - Spearman with the feature's noise share is 0.995.
  - The noise share of the expected squared pairwise distance rises from 0.366 (raw) to 0.419 (standardized).
  - The effect is real but modest: the feature SDs differ only by a factor 1.82, because the common noise floor compresses them.
  - For Model A's standardized inputs the noise share is 0.156.

Pairwise Euclidean distances between the 1440 training rows (1,036,080 pairs); `nn` is the median nearest-neighbour distance:

| input space | inputs | p5 | median | p95 | RMS | nn |
|:--|--:|--:|--:|--:|--:|--:|
| V standardized (B, D) | noisy | 2.67 | 4.43 | 8.15 | 5.10 | 1.72 |
| V standardized (B, D) | clean | 0.67 | 2.87 | 7.20 | 3.88 | 0.16 |
| V raw p.u. (C, E) | noisy | 0.0072 | 0.0122 | 0.0234 | 0.0144 | 0.0047 |
| V raw p.u. (C, E) | clean | 0.0020 | 0.0085 | 0.0212 | 0.0114 | 0.0005 |
| V raw, internal units (C, E) | noisy | 2.57 | 4.34 | 8.32 | 5.10 | 1.66 |
| V raw, internal units (C, E) | clean | 0.70 | 3.01 | 7.52 | 4.06 | 0.16 |
| P, Q, V standardized (A) | noisy | 4.51 | 7.47 | 12.24 | 8.37 | 3.18 |
| P, Q, V standardized (A) | clean | 3.26 | 6.70 | 11.68 | 7.69 | 1.70 |

- **Common scaling.** The raw inputs in internal units (divided by the common S_x = 28.153 × 1e-4 p.u.) have exactly the RMS distance of the standardized inputs, as the reparameterization requires.
  - Their quantiles differ only through the per-feature reweighting.
- **Measurement noise dominates the local geometry.**
  - Clean |V| inputs have a median nearest-neighbour distance about 10× smaller than noisy ones.
  - Two operating points can never appear closer than the noise floor, so the GP cannot resolve structure below it.
- **Targets.**
  - s_i = 12.19–35.05 × 1e-4 p.u.
  - S_y = 21.179 × 1e-4 p.u.
  - s_i²/S_y² = 0.33–2.74: the factor by which standardized outputs give a bus a larger prior amplitude than mean-centred outputs.

## 3. Scale adaptation and training

**Reparameterization (PROTOCOL.md section 4).**

- **Raw p.u. inputs (C, E)** are fitted through u = (x − m)/S_x, with one training scalar S_x = sqrt(mean_d s_d²) = 2.8153e-03 p.u.
  - Because the RBF kernel depends only on ‖x − x'‖/ℓ, this is exactly the raw-p.u. model with ℓ_pu = S_x·ℓ.
  - The repository start ℓ = 1 and bounds [1e-2, 1e3] become ℓ_pu = 2.815e-03 p.u. and [2.82e-05, 2.82] p.u.
  - S_x is the ratio of the RMS pairwise distances of raw and standardized inputs (2D·S_x² versus 2D for the mean squared distance), so start and bounds sit at the same position relative to the data in both configurations.
- **Mean-centred outputs (D, E)** are fitted through (y − ȳ)/S_y, with one scalar for all outputs, S_y = 2.1179e-03 p.u.
  - c: start 4.485e-06 p.u.², bounds [4.49e-09, 4.49e-03] p.u.².
  - w_i: start 4.49e-09 p.u.², bounds [4.49e-14, 4.49e-06] p.u.².
  - α_pu = 4.49e-16 p.u.².
  - LML_pu = LML_internal − nT log S_y.
- **Standardized outputs (A, B, C)** scale each output by its own s_i. Their LML_pu carries −n Σ_i log s_i.

Applying the repository defaults literally to p.u. data would confound the comparison:

- ℓ = 1 p.u. is 69 times the RMS pairwise distance;
- the c lower bound of 1e-3 p.u.² is 223 times the mean output variance;
- α = 1e-10 p.u.² is 2.2e5 times the relative jitter of the standardized models.

The equivalence is verified numerically in section 1.

**Per-output-noise stage** (final models):

| model | ℓ (internal) | ℓ_pu | ℓ / median distance | ℓ / median nn distance | RBF corr. at median distance | c (internal) | c_pu,i median (1e-6 p.u.²) | w_i median (internal) | w_i,pu median (1e-8 p.u.²) | λ_i = w_i/c median | effective dof median | LML internal | Jacobian −n Σ log κ_i | LML_pu | L-BFGS-B iterations, max abs. gradient | parameter at a bound |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 36.979 | per feature ℓ·s_d | 4.95 | 11.62 | 0.980 | 9.241 | 36.64 | 0.0287 | 10.60 | 0.0031 | 89.2 | 15,843.8 | 386,209.2 | 402,053.1 | 11, 0.017 | none |
| B | 15.908 | per feature ℓ·s_d | 3.59 | 9.26 | 0.962 | 3.885 | 15.40 | 0.0823 | 30.47 | 0.0212 | 39.3 | -14,326.8 | 386,209.2 | 371,882.5 | 9, 0.086 | none |
| C | 14.848 | 0.0418 | 3.42 | 8.95 | 0.958 | 3.546 | 14.06 | 0.0817 | 30.36 | 0.0230 | 40.0 | -14,151.9 | 386,209.2 | 372,057.3 | 10, 0.011 | none |
| D | 17.007 | per feature ℓ·s_d | 3.84 | 9.90 | 0.967 | 4.558 | 20.45 | 0.0678 | 30.42 | 0.0149 | 40.5 | -9,492.9 | 381,262.2 | 371,769.2 | 13, 0.003 | none |
| E | 16.086 | 0.0453 | 3.70 | 9.70 | 0.964 | 3.924 | 17.60 | 0.0677 | 30.38 | 0.0173 | 39.4 | -9,308.3 | 381,262.2 | 371,953.8 | 10, 0.030 | none |

**Shared-noise stage** (warm start):

| model | ℓ | c | w | LML internal | any bound |
|:--|--:|--:|--:|--:|--:|
| A | 35.900 | 8.786 | 0.0303 | 15,037.8 | False |
| B | 15.810 | 3.859 | 0.0877 | -14,915.2 | False |
| C | 15.010 | 3.609 | 0.0872 | -14,743.4 | False |
| D | 16.875 | 5.004 | 0.0820 | -12,913.3 | False |
| E | 15.052 | 4.021 | 0.0812 | -12,687.3 | False |

**Convergence.**

- Every L-BFGS-B run of both stages reports convergence (relative reduction of f).
- The largest |∂LML/∂log θ| at a final optimum is 0.086 nats. This is negligible against LMLs of order 1e4.
- No hyperparameter reaches a bound: neither c nor ℓ in either stage, and none of the 43 w_i of any model.
- The free length scales stay far inside their bounds.

**Length scales, compared scale-free.**

- All five length scales are long relative to the input distances: ℓ is 3.4–5.0 times the median pairwise distance and 9.0–11.6 times the median nearest-neighbour distance.
- The RBF correlation between two typical training inputs is 0.958–0.980.
- A's absolute ℓ (37.0) is larger than B's (15.9), but its input space has 35 instead of 13 informative dimensions. Relative to the median distance the two differ by a factor 1.38.

**Training evidence.**

LML_pu is comparable across all five models because they share the same p.u. targets. Ordered by LML_pu: A (+0), C (-29,996), E (-30,099), B (-30,171), D (-30,284) nats relative to A.

- **P and Q.** Removing them costs 30,171 nats.
- **Scaling.** Among the voltage-only models the differences are much smaller: raw inputs +175 (C − B) and +185 (E − D) nats; mean-centred outputs -113 (D − B) and -103 (E − C) nats.
- **Output scale.** Standardized outputs fit the training data slightly better than a common prior amplitude. This is consistent with the buses' |V| variability differing by a factor of almost 3.
- **Noise-to-signal ratio.** The median λ_i = w_i/c is 0.0031 for A and 0.0149–0.0230 for B–E. The voltage-only models attribute a much larger part of the target variation to the White Noise.

Figure: [hyperparameters](figures/hyperparameters.png). Figure: [preprocessing diagnostics](figures/preprocessing_diagnostics.png).

## 4. Results on the calibration days (primary)

**Point accuracy, probabilistic scores and calibration** (p.u. after back-transformation; RMSE, MAE, CRPS, widths and σ in 1e-4 p.u.; MACE in percentage points):

| buses | model | RMSE | MAE | NLPD | CRPS | cov 50 | cov 90 | cov 95 | cov 99 | width 95 | MACE | RMS z | RMS σ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| all 43 | A | 3.902 | 2.770 | -6.5588 | 1.996 | 54.9 % | 91.9 % | 95.6 % | 98.5 % | 14.29 | 2.23 | 0.983 | 3.810 |
| all 43 | B | 6.165 | 4.659 | -6.0503 | 3.312 | 52.7 % | 90.8 % | 95.4 % | 98.8 % | 23.46 | 1.16 | 0.978 | 6.165 |
| all 43 | C | 6.157 | 4.652 | -6.0510 | 3.310 | 52.6 % | 90.7 % | 95.2 % | 98.8 % | 23.40 | 1.08 | 0.980 | 6.145 |
| all 43 | D | 6.168 | 4.658 | -6.0503 | 3.313 | 52.8 % | 90.7 % | 95.3 % | 98.8 % | 23.48 | 1.16 | 0.978 | 6.169 |
| all 43 | E | 6.179 | 4.662 | -6.0499 | 3.316 | 52.7 % | 90.7 % | 95.2 % | 98.8 % | 23.43 | 1.11 | 0.980 | 6.155 |
| 30 unmeasured | A | 3.835 | 2.727 | -6.5642 | 1.968 | 55.4 % | 92.1 % | 95.8 % | 98.5 % | 14.20 | 2.47 | 0.980 | 3.771 |
| 30 unmeasured | B | 5.984 | 4.562 | -6.0595 | 3.247 | 53.1 % | 90.8 % | 95.4 % | 98.8 % | 23.13 | 1.31 | 0.976 | 6.024 |
| 30 unmeasured | C | 5.978 | 4.557 | -6.0599 | 3.245 | 53.0 % | 90.7 % | 95.3 % | 98.8 % | 23.07 | 1.23 | 0.978 | 6.007 |
| 30 unmeasured | D | 5.985 | 4.560 | -6.0596 | 3.247 | 53.2 % | 90.8 % | 95.4 % | 98.8 % | 23.14 | 1.31 | 0.975 | 6.026 |
| 30 unmeasured | E | 5.994 | 4.563 | -6.0593 | 3.250 | 53.1 % | 90.7 % | 95.2 % | 98.8 % | 23.09 | 1.25 | 0.978 | 6.014 |
| 13 measured | A | 4.051 | 2.870 | -6.5462 | 2.063 | 53.8 % | 91.3 % | 95.3 % | 98.5 % | 14.49 | 1.66 | 0.990 | 3.900 |
| 13 measured | B | 6.566 | 4.883 | -6.0291 | 3.464 | 51.9 % | 90.6 % | 95.3 % | 98.8 % | 24.24 | 0.82 | 0.984 | 6.478 |
| 13 measured | C | 6.550 | 4.871 | -6.0304 | 3.458 | 51.7 % | 90.6 % | 95.1 % | 98.8 % | 24.17 | 0.72 | 0.985 | 6.453 |
| 13 measured | D | 6.572 | 4.885 | -6.0289 | 3.466 | 52.0 % | 90.5 % | 95.2 % | 98.8 % | 24.27 | 0.83 | 0.983 | 6.486 |
| 13 measured | E | 6.585 | 4.889 | -6.0284 | 3.470 | 51.9 % | 90.6 % | 95.2 % | 98.9 % | 24.21 | 0.79 | 0.986 | 6.469 |

**Latent versus White-Noise variance** (variances in 1e-8 p.u.², σ in 1e-4 p.u.):

| model | mean latent var. | mean White Noise | latent share of mean σ² | median latent share | p95 latent share | RMS σ unmeasured | RMS σ measured | latent share unmeasured | latent share measured |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 1.124 | 13.39 | 7.7 % | 5.0 % | 19.4 % | 3.771 | 3.900 | 7.6 % | 8.0 % |
| B | 1.227 | 36.78 | 3.2 % | 2.3 % | 7.7 % | 6.024 | 6.478 | 3.2 % | 3.3 % |
| C | 1.311 | 36.46 | 3.5 % | 2.4 % | 8.4 % | 6.007 | 6.453 | 3.5 % | 3.5 % |
| D | 1.150 | 36.91 | 3.0 % | 2.4 % | 8.0 % | 6.026 | 6.486 | 3.1 % | 2.9 % |
| E | 1.178 | 36.71 | 3.1 % | 2.3 % | 8.5 % | 6.014 | 6.469 | 3.2 % | 3.0 % |

**Temporal sensitivity and error discrimination.** Columns:

- σ CV, p95/p5 and Spearman are per-bus quantities over time (bus median; Spearman shows min–max in brackets).
- The decile columns give the ratio of the top to the bottom within-bus σ decile, for RMS σ and for RMSE.
- Slope is the log-log slope of the RMSE on RMS σ across those deciles (1 is ideal).
- nn/ℓ is the median nearest-neighbour distance from an evaluated input to the training inputs, divided by ℓ.
- ρ(σ, nn) is the bus-median Spearman between σ and that distance.

| model | σ CV | σ p95/p5 | Spearman(σ, abs. e) | temporal C | buses C > 0.5 | pooled Pearson | decile ratio σ / RMSE | slope | nn/ℓ | ρ(σ, nn) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 5.45 % | 1.100 | 0.106 (0.074–0.173) | 0.535 | 43/43 | 0.379 | 1.141 / 1.74 | 3.6 | 0.092 | 0.87 |
| B | 1.55 % | 1.037 | 0.026 (0.008–0.134) | 0.509 | 43/43 | 0.353 | 1.047 / 1.36 | 6.5 | 0.109 | 0.79 |
| C | 1.92 % | 1.040 | 0.035 (0.017–0.136) | 0.512 | 43/43 | 0.350 | 1.056 / 1.38 | 5.9 | 0.112 | 0.79 |
| D | 1.59 % | 1.039 | 0.026 (0.005–0.140) | 0.509 | 43/43 | 0.354 | 1.043 / 1.36 | 7.1 | 0.102 | 0.79 |
| E | 1.87 % | 1.039 | 0.033 (0.012–0.151) | 0.511 | 43/43 | 0.356 | 1.049 / 1.41 | 7.0 | 0.103 | 0.79 |

**Matched predictions** (same bus, |μ_a − μ_b| ≤ δ_i with δ_i = 0.1 × A's calibration-day RMSE, identical for all models):

| model | pairs | predicted σ ratio s | realized RMSE ratio r | concordance | concordance, cross-day pairs | log r / log s | pairs with σ ratio ≥ 1.1 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| A | 419,249 | 1.0211 | 1.0109 | 0.5077 | 0.5073 | 0.52 | 2.79 % |
| B | 423,202 | 1.0085 | 1.0288 | 0.5088 | 0.5090 | 3.37 | 0.17 % |
| C | 425,271 | 1.0094 | 1.0317 | 0.5095 | 0.5093 | 3.33 | 0.35 % |
| D | 422,626 | 1.0080 | 1.0270 | 0.5075 | 0.5076 | 3.34 | 0.27 % |
| E | 423,187 | 1.0084 | 1.0315 | 0.5083 | 0.5080 | 3.69 | 0.49 % |

**Spatial sensitivity** (σ and RMSE in 1e-4 p.u.):

| model | RMS σ unmeas. | RMSE unmeas. | RMS σ meas. | RMSE meas. | σ ratio unmeas./meas. | RMSE ratio unmeas./meas. | spatial Spearman RMS σ_i vs RMSE_i | cross-bus C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 3.771 | 3.835 | 3.900 | 4.051 | 0.967 | 0.947 | 1.000 | 0.706 |
| B | 6.024 | 5.984 | 6.478 | 6.566 | 0.930 | 0.911 | 0.990 | 0.646 |
| C | 6.007 | 5.978 | 6.453 | 6.550 | 0.931 | 0.913 | 0.990 | 0.644 |
| D | 6.026 | 5.985 | 6.486 | 6.572 | 0.929 | 0.911 | 0.990 | 0.647 |
| E | 6.014 | 5.994 | 6.469 | 6.585 | 0.930 | 0.910 | 0.990 | 0.647 |

### Representative days

Each figure shows, for buses 39 (unmeasured, largest RMSE), 29 (unmeasured, smallest) and 40 (measured, largest):

- the true |V|;
- each model's predictive mean and 95 % prediction interval, one row per model;
- the σ of all five models over the day (bottom row).

Calibration days (primary):

- [day 38 (min load)](figures/representative_calibration_day_38.png)
- [day 1 (median load)](figures/representative_calibration_day_1.png)
- [day 357 (max load)](figures/representative_calibration_day_357.png)

Test days (exploratory):

- [day 37 (min load)](figures/representative_test_day_37.png)
- [day 345 (median load)](figures/representative_test_day_345.png)
- [day 12 (max load)](figures/representative_test_day_12.png)

What the figures show:

- B–E are visually indistinguishable from one another.
- A's band is narrower and follows the truth more closely.
- The σ of B–E is almost flat over the day. It rises only at isolated time steps, which coincide with some of A's σ peaks (for example near 18:00 on calibration day 1 and near 09:30 on test day 12).
- Test day 12 shows the failure mode. At buses 39 and 40, the B–E means lie above the truth for several hours before noon, while their bands stay as wide as at any other time. The error grows, but σ does not signal it.

## 5. The five comparisons (calibration days)

Differences are left − right, with day-block bootstrap 95 % intervals (2000 resamples of the 15 days, seed 20261208, the same resamples for all models). RMSE is the relative change; CRPS is in 1e-4 p.u.; |coverage₉₅ − 0.95| is in percentage points. The last four columns count the buses (of 43) where the left model has a higher temporal C, a larger σ CV, a larger RMS σ and a lower RMSE.

| comparison | effect | RMSE change | Δ NLPD | Δ CRPS | Δ \|log RMS z\| | Δ \|cov95 − 0.95\| | Δ bus-median Spearman | higher C | larger σ CV | larger RMS σ | lower RMSE |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| B − A | removing P and Q inputs | +58.02 [+50.65, +65.70] % | +0.5085 [+0.4534, +0.5531] | +1.3159 [+1.2112, +1.4143] | +0.0046 [-0.0483, +0.0349] | -0.27 [-1.07, +0.52] | -0.0800 [-0.1644, -0.0184] | 0/43 | 0/43 | 43/43 | 0/43 |
| C − B | input standardization (standardized outputs) | -0.14 [-0.61, +0.31] % | -0.0007 [-0.0052, +0.0032] | -0.0027 [-0.0178, +0.0119] | -0.0017 [-0.0060, +0.0034] | -0.14 [-0.27, +0.22] | +0.0098 [-0.0043, +0.0355] | 36/43 | 43/43 | 4/43 | 9/43 |
| D − B | output standardization (standardized inputs) | +0.05 [-0.16, +0.27] % | +0.0000 [-0.0018, +0.0024] | +0.0008 [-0.0051, +0.0081] | +0.0005 [-0.0014, +0.0024] | -0.04 [-0.09, +0.08] | +0.0003 [-0.0091, +0.0050] | 16/43 | 21/43 | 33/43 | 34/43 |
| E − C | output standardization (raw p.u. inputs) | +0.36 [+0.06, +0.74] % | +0.0011 [-0.0010, +0.0041] | +0.0067 [-0.0001, +0.0154] | -0.0001 [-0.0023, +0.0028] | -0.00 [-0.06, +0.06] | -0.0027 [-0.0096, +0.0033] | 8/43 | 19/43 | 38/43 | 34/43 |
| E − D | input standardization (mean-centred outputs) | +0.17 [-0.30, +0.60] % | +0.0004 [-0.0038, +0.0040] | +0.0032 [-0.0110, +0.0168] | -0.0023 [-0.0062, +0.0039] | -0.10 [-0.25, +0.19] | +0.0068 [-0.0045, +0.0328] | 42/43 | 43/43 | 5/43 | 10/43 |

**Discrimination versus magnitude** (PROTOCOL.md section 7.1). Better error discrimination requires both of the following:

- the bus-median Spearman difference is positive with its interval excluding 0;
- a higher temporal C at more than half of the buses.

Worse discrimination requires the mirror image of both. This is a reporting extension: PROTOCOL.md section 7.1 defines only the better case.

| comparison | bus-median σ CV (right → left) | RMS σ, 1e-4 p.u. (right → left) | verdict |
|:--|--:|--:|--:|
| B − A | 5.45 → 1.55 % | 3.810 → 6.165 | worse error discrimination (mirror of the rule) |
| C − B | 1.55 → 1.92 % | 6.165 → 6.145 | more variable variances without better error discrimination |
| D − B | 1.55 → 1.59 % | 6.165 → 6.169 | larger and more variable variances without better error discrimination |
| E − C | 1.92 → 1.87 % | 6.145 → 6.155 | larger variances without better error discrimination |
| E − D | 1.59 → 1.87 % | 6.169 → 6.155 | more variable variances without better error discrimination |

Interaction (whether the effect of one scaling depends on the other) is summarized in finding 5. Its only signal at the interval level is in accuracy, and it is below 0.5 % of RMSE.

Figures:

- [bootstrap differences](figures/bootstrap_differences.png);
- [discrimination versus magnitude](figures/discrimination_vs_magnitude.png);
- [temporal uncertainty](figures/temporal_uncertainty.png);
- [per-bus uncertainty](figures/per_bus_uncertainty.png);
- [variance components](figures/variance_components.png);
- [matched pairs](figures/matched_pairs.png);
- [calibration curves](figures/calibration_curves.png);
- [reliability](figures/reliability.png).

## 6. Test days (exploratory)

The 61 test days were examined in earlier experiments, so these results are exploratory. They were not used to choose, tune or change anything.

| model | inputs | input scaling | output scaling | ℓ / median distance | LML_pu − A (nats) | RMSE (1e-4 p.u.) | MAE (1e-4 p.u.) | NLPD | CRPS (1e-4 p.u.) | coverage 95 % | width 95 % (1e-4 p.u.) | RMS z | RMS σ (1e-4 p.u.) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | P, Q, V | standardized | standardized | 4.95 | +0 | 4.176 | 2.939 | -6.466 | 2.132 | 93.8 % | 14.24 | 1.076 | 3.798 |
| B | V only | standardized | standardized | 3.59 | -30,171 | 6.200 | 4.733 | -6.034 | 3.360 | 95.0 % | 23.45 | 0.996 | 6.161 |
| C | V only | raw p.u. | standardized | 3.42 | -29,996 | 6.196 | 4.731 | -6.035 | 3.358 | 94.9 % | 23.38 | 0.997 | 6.141 |
| D | V only | standardized | mean-centred | 3.84 | -30,284 | 6.206 | 4.736 | -6.033 | 3.363 | 95.0 % | 23.46 | 0.996 | 6.165 |
| E | V only | raw p.u. | mean-centred | 3.70 | -30,099 | 6.227 | 4.743 | -6.032 | 3.368 | 94.9 % | 23.41 | 0.999 | 6.151 |

| model | latent share of σ² | σ CV (bus median) | σ p95/p5 (bus median) | Spearman(σ, abs. e) (bus median) | temporal C (bus median) | pooled Spearman | cross-bus C | spatial Spearman RMS σ_i vs RMSE_i | unmeasured/measured: RMS σ / RMSE | matched concordance | matched log r / log s |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | 7.1 % | 5.04 % | 1.087 | 0.050 | 0.517 | 0.299 | 0.702 | 1.000 | 0.967 / 0.956 | 0.4998 | 1.79 |
| B | 3.1 % | 1.79 % | 1.034 | 0.017 | 0.506 | 0.237 | 0.639 | 0.993 | 0.930 / 0.928 | 0.5037 | 1.10 |
| C | 3.3 % | 2.36 % | 1.035 | 0.026 | 0.509 | 0.239 | 0.638 | 0.996 | 0.931 / 0.929 | 0.5045 | 1.60 |
| D | 2.9 % | 1.84 % | 1.035 | 0.017 | 0.506 | 0.238 | 0.640 | 0.992 | 0.929 / 0.928 | 0.5038 | 1.16 |
| E | 3.0 % | 2.29 % | 1.034 | 0.026 | 0.509 | 0.242 | 0.639 | 0.994 | 0.930 / 0.926 | 0.5045 | 1.57 |

| comparison | RMSE change | Δ NLPD | Δ bus-median Spearman | higher temporal C | verdict |
|:--|--:|--:|--:|--:|--:|
| B − A | +48.49 [+41.95, +55.34] % | +0.4318 [+0.3638, +0.4910] | -0.0333 [-0.0725, +0.0008] | 0/43 | larger variances without better error discrimination |
| C − B | -0.07 [-0.25, +0.17] % | -0.0009 [-0.0023, +0.0008] | +0.0095 [+0.0006, +0.0216] | 39/43 | better error discrimination |
| D − B | +0.10 [-0.00, +0.22] % | +0.0011 [+0.0003, +0.0021] | +0.0002 [-0.0028, +0.0028] | 26/43 | larger and more variable variances without better error discrimination |
| E − C | +0.49 [+0.25, +0.75] % | +0.0024 [+0.0012, +0.0037] | -0.0004 [-0.0072, +0.0009] | 24/43 | larger variances without better error discrimination |
| E − D | +0.32 [+0.00, +0.70] % | +0.0004 [-0.0012, +0.0023] | +0.0088 [-0.0000, +0.0177] | 43/43 | more variable variances without better error discrimination |

Full per-scope tables are in `metrics/test_days/`.

## 7. Mechanisms: demonstrated findings and hypotheses

### Demonstrated by the results

1. **The White Noise caps the temporal variability of σ.**
   - The predictive variance is σ_i²(t) = w_i + v_i(t), with w_i constant over time. Its temporal variation comes only from the latent variance v_i(t).
   - v_i(t) is 7.7 % (A) and 3.0 %–3.5 % (B–E) of the mean predictive variance.
   - The σ ratios observed over time lie close to, and below, the bound sqrt(1/(1 − latent share)) (summary, finding 1).
   - This holds for every input set and every scaling.
2. **The latent variance is small because ℓ is long relative to the data spacing.**
   - ℓ is 9–12 times the training nearest-neighbour distance.
   - An evaluated input lies at a median 0.09–0.11 ℓ from its nearest training input (input novelty, section 4). Every calibration-day input therefore lies well inside the training cloud, in RBF terms.
   - The bus-median Spearman between σ and that distance is 0.79–0.87: σ does respond to input novelty, but the novelty range is small.
3. **P and Q change the White Noise, not the latent variance.**
   - The mean latent variance is 1.12 (A) versus 1.23 (B) × 1e-8 p.u.². Its variability over time is also similar: bus-median latent-SD p95/p5 3.20 versus 3.09, CV 0.49 versus 0.39.
   - The median w_i,pu is 10.6 versus 30.5 × 1e-8 p.u.². It matches the realized calibration-day error level: bus-median MSE 10.7 versus 30.8 × 1e-8 p.u.².
   - B's flatter σ therefore follows mainly from its ×2.9 larger White Noise. That noise dilutes a latent variance of similar size and variability.
   - Removing P and Q does not make the latent variance less input-dependent; it adds irreducible, homoscedastic error. Including P and Q is therefore not what limits the sensitivity.
   - Why the error grows is the subject of hypothesis H-a below.
4. **Input standardization acts only through the relative feature weights.**
   - B and C (and D and E) see exactly the same RMS input distances. They differ only in the weight S_x²/s_d² (0.53–1.75), which standardization gives to the noisy low-SNR buses.
   - Raw inputs reduce the noise share of the distances. Consistently with this, the latent variance is slightly larger and more variable with raw inputs:
     - latent share: 3.5 % versus 3.2 % (C versus B);
     - bus-median latent-SD CV: 0.43 versus 0.39 (C versus B) and 0.43 versus 0.39 (E versus D);
     - σ CV: 1.92 % versus 1.55 %;
     - the temporal C is higher at most buses.
   - The size of the effect is bounded by mechanism 1.
5. **Output standardization acts only through the cross-bus allocation of c_pu,i.**
   - Within a bus, the predictive mean and the time profile of σ depend only on (ℓ, λ_i) (PROTOCOL.md section 4.3). Mean centring changed ℓ by a few per cent and λ_i moderately.
   - Across buses, the free per-bus w_i,pu absorbs the bus-level error scale under both scalings. The allocated latent amplitude only matters for the ≈ 3 % latent share.
   - Hence the spatial ranking (spatial Spearman ≈ 0.99) and the measured/unmeasured σ ratio are unchanged.
6. **Larger or more variable σ is not better discrimination.**
   - Within buses, the RMSE grows across σ deciles much faster than σ: log-log slopes 3.6–7.1, against an ideal of 1.
   - Overall, matched pairs show a concordance close to 0.5 for all models, because almost all of them differ in σ by less than 10 %.
   - In the rare B–E pairs whose σ differ by 10–25 %, the concordance is 0.71–0.81 and the error ratio far exceeds the σ ratio (summary, finding 6).
   - The σ ordering therefore carries weak but real information on the error (all temporal C > 0.5), and σ peaks point the right way. The σ magnitudes, however, are compressed several-fold. No scaling changes this.

### Hypotheses (consistent with the results, not tested here)

- **H-a. Heteroscedastic input noise.** The dominant error source of the voltage-only models is the propagation of input measurement noise. Its size depends on the local sensitivity of the clean |V| to the noisy inputs, so it is heteroscedastic, but an output-noise GP can represent it only as a constant w_i. Testing this would need an input-noise-aware or heteroscedastic likelihood, which is outside this protocol.
- **H-b. Dense, stationary training coverage.** The 15 winter training days cover the operating range of the calibration and test days so densely, relative to ℓ, that a stationary RBF latent variance cannot separate easy from hard operating points. Days with more novel operating points (another season) would be needed to test this.
- **H-c. Raw-input advantage.** The small raw-input advantage in discrimination would grow if the per-feature SNR differences were larger, for example with heterogeneous meter classes. This is not testable with the present, uniform |V| noise model.

## 8. Limitations

- **One season, one network, one sensor placement, one noise realization per day set.** The bootstrap resamples days only; it does not capture variability in placement or noise.
- **Few calibration days.** With 15 calibration days, the day-block bootstrap intervals of small effects (C − B, E − D) are wide, so a consistent per-bus direction can coexist with an interval that includes 0.
- **Test days are not a clean holdout.** They were used in earlier experiments and are reported as exploratory.
- **Single default start.** The protocol fixes the single default-start optimization. The pre-specified far-start restarts were uninformative (deviation 1). The supplementary local restarts only establish local uniqueness of each optimum.
- **Model A differs in more than its inputs.** It also differs in dimensionality and in its zero-injection columns, so B − A is the effect of the whole input set, not of P and Q alone.
- **Mean-centring and raw scaling use one common scalar.** They are exact reparameterizations of the p.u. models, but the start, bounds and jitter of the p.u. models are therefore themselves scaled by S_x and S_y. This is the documented, intended adaptation, not the repository defaults applied to p.u. numbers.

## 9. Files and reproduction

```
python scripts/run_voltage_only_experiment.py --stage diagnostics
python scripts/run_voltage_only_experiment.py --stage train
python scripts/run_voltage_only_experiment.py --stage local-restarts
python scripts/run_voltage_only_experiment.py --stage evaluate
python scripts/run_voltage_only_experiment.py --stage report
```

| Path | Contents |
|:--|:--|
| `preprocessing/` | training-only feature, noise, SNR, distance and scale diagnostics |
| `inputs/` | Model A checkpoints, extracted predictions and provenance |
| `checkpoints/` | B–E, both stages |
| `models/` | hyperparameters (internal and p.u.), per-bus training tables, shared stage, optimization logs |
| `validation/` | artifact, scaling, literal-p.u., jitter, reload, restart and evaluation checks |
| `predictions/` | B–E per day set (p.u.: mean, variance, latent variance, White Noise) |
| `metrics/{calibration,test}_days/` | all metrics of PROTOCOL.md section 7 |
| `metrics/input_novelty.csv` | nearest-neighbour distance of evaluated inputs relative to ℓ |
| `figures/` | all figures, including the representative days |

Runtime (4-vCPU container, CPU, float64):

- training stage 267 s, including the pre-specified restarts;
- evaluation stage 366 s.

Representative days:

- calibration days 38, 1, 357 (lowest, median and highest mean measured load);
- test days 37, 345, 12;
- buses 39, 29 and 40.
