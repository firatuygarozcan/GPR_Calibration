# Two-stage GPR: frozen voltage GP + held-out squared-residual GP (winter, |V|)

Self-contained technical report of the experiment on branch `experiment/two-stage-residual-gp`. Protocol (committed before any test prediction): [`../PROTOCOL.md`](../PROTOCOL.md). Status: **exploratory** — the 61 winter test days were already examined in earlier experiments of this repository.

## 1. Summary

**Question.** The task was to see whether a second GP (GP2) gives a better uncertainty than the original GPR σ. GP2 learns the input-dependent expected squared prediction error of a frozen per-output-noise GPR (GP1) from days GP1 never saw. The setting is winter, |V| at all 43 non-reference buses, with zero-injection P/Q fixed at exact zeros.

**Answer on the 61 test days: no.** Model C (GP1 mean, GP2 variance) is worse calibrated and scores worse than Model B (the same mean with GP1's own predictive σ):

- **Pooled, all scopes.** C loses on every pre-registered criterion: NLPD, CRPS, RMS z, coverage and daily calibration.
- **Per bus.** C beats B on 0 of 43 buses for each of NLPD, CRPS, cov95 and RMS z.
- **Bootstrap.** The day-block bootstrap intervals for C − B exclude zero, with C worse, for all four summary metrics.

B is already close to marginally calibrated: RMS z 1.08 and 95 % coverage 0.938, against 0.877 for C.

Two mechanisms explain the result:

1. **Non-positive GP2 means.**
   - The GP2 mean is ≤ 0 for 3.06 % of test predictions. Every bus is affected (1.2 %–10.4 %) and so is every day.
   - The pre-registered numerical floor turns these predictions into σ ≈ 2·10⁻⁷ p.u.
   - That gives C a pooled mean NLPD of 3.7·10⁴ nats (B: −6.47) and an RMS z of 273.
2. **Over-dispersion.** With the floored predictions removed, C is still overconfident:
   - RMS z 1.50 against 1.08, and NLPD −6.04 against −6.46.
   - Within a bus, σ_C varies by a factor of 3.4 (P95/P5), while the realized RMSE changes by only 1.8× across C's σ deciles.
   - In its lowest-σ decile, C predicts an RMS σ of 1.31·10⁻⁴ p.u. against a realized RMSE of 3.15·10⁻⁴ p.u.

**What GP2 does contribute.** σ_C does carry some information about the size of the error, more than the almost constant GPR σ:

- The within-bus Spearman correlation of σ with |error| has a median of 0.14 for C, against 0.05 for B and 0.08 for A. C is higher than B on 34 of 43 buses.
- In pairs of timesteps with near-identical means at the same bus, the larger σ_C points to the larger error in 53.3 % of pairs (B: 50.0 %). The realized error ratio rises steadily with C's σ ratio.

But C's σ ratios exaggerate the error ratios by far: in pairs where σ_C differs by 2× or more, it predicts an RMS ratio of 3.1 against a realized 1.25. So GP2 adds **more variability than information**, and its uncertainty is **not better calibrated**.

**Smaller results.**
- Halving GP1's training data (Model B against Model A on 30 days) costs 3.3 % RMSE and 2.5 % CRPS, while B is marginally better calibrated than A.
- Training GP2 takes 76 s, against 18 s for GP1.

The test period had been examined in earlier experiments of this repository, so these results are exploratory.

## 2. Setup

SimBench LV network `1-LV-semiurb4--2-sw`, 44 buses (bus 0 = reference). Noisy P, Q, |V| at the 13 measured buses (30 % placement, seed 42), clean AC power-flow |V| as truth at all 43 non-reference buses, 15-min resolution, 96 steps per day. Measurement noise, sensor placement, network and GP code are those of the calibration pilot (PhI-GPR port), unchanged.

**Zero-injection inputs.** `two_stage/zero_injection.py` is a byte-identical copy of `heteroscedastic/zero_injection.py` at commit `e902c52`. Buses 2, 15, 18, 38 have no injecting element and zero P/Q at every power-flow step. The P/Q columns of the measured ZI buses (2, 15; formerly pure noise around 0) are replaced by exact zeros, exact-zero P/Q columns are added for the unmeasured ZI buses (18, 38), and no noise is added to them. All other measurements, including the |V| of buses 2 and 15, keep their original noisy values. 43 input columns (35 physical measurements + 8 known zeros; the known zeros are 0 after scaling and do not change RBF distances).

**Split** (block-centre rule on the 30 original training days, 15 blocks of 2; centres → residual set):

| set | days | days of year | weekend days |
|---|---|---|---|
| GP1 training | 15 | 4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366 | 5 |
| residual generation / GP2 training | 15 | 1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363 | 4 |
| test (original, unchanged) | 61 | all other winter days | 18 |

Original training days keep their `TRAIN_NOISE_SEED` noise realization, test days `TEST_NOISE_SEED`.

## 3. Method

**GP1.** The repository's per-output-noise GP (one RBF kernel `c·RBF(ℓ)` shared by the 43 outputs, one learned White-Noise level `w_i` per bus, jitter `α = 1e-10`, input `StandardScaler` and per-output target normalization fitted on the training rows), warm-started from the shared-kernel GP, L-BFGS-B type-II ML (`pipeline.fit_gp`, unchanged). Trained on the 15 GP1 days, saved and frozen (SHA-256 in `frozen_record.json`).

**GP2.** Frozen GP1 predicts the 15 residual days, which it has never seen. Targets `z_it = (y_it − μ1_i(x_t))²` for all 43 buses and 1 440 timesteps. GP2 is a second, independent instance of the same per-output-noise architecture on the same ZI-treated inputs, with its own scaler, its own target normalization and its own hyperparameters (shared RBF `c₂, ℓ₂`, one noise level per bus), fitted only on the residual days. Its posterior mean `m2_i(x)` estimates `E[(y_i − μ1_i(x))² | x]`. Raw squared residuals are modelled (a log transform would estimate a geometric mean; `E[log χ²₁] = −1.27`). GP2's Gaussian likelihood is a working likelihood; its posterior variance is not used.

**Positivity safeguard.** `v_C,i(x) = max(m2_i(x), v_floor,i)` with `v_floor,i = w_min · s1_i²`, `w_min = 1e-8` (lower White-Noise bound of the repository's `KernelSpec`) and `s1_i` GP1's training standard deviation of bus `i`: the smallest predictive variance the GP infrastructure can represent for that bus, i.e. a numerical representability limit (σ floor = 1e-4 · s1_i), not a calibration device. Fixed before any residual was computed.

**Final distribution.** Model C: `N(μ1_i(x), v_C,i(x))`. GP1's latent variance, GP1's White Noise and GP2's posterior variance are not added: the held-out squared error already contains GP1's estimation error, its residual error and its conditional bias. Since `E[(y − μ1)² | x] = Var(y | x) + b(x)²` with `b(x) = E[y | x] − μ1(x)`, the Gaussian centred at `μ1` matches the conditional second moment; it is the exact conditional distribution only if `b(x) = 0` and the error is Gaussian. It is used as an approximation.

| Model | Definition |
|---|---|
| A | GP1 trained on 30 days, original GPR uncertainty (latent variance + learned White Noise) |
| B | GP1 trained on 15 days, original GPR uncertainty (latent variance + learned White Noise) |
| C | GP1 trained on 15 days (mean of B), variance = GP2 mean trained on 15 held-out residual days |

B and C use the same frozen GP1, so their means are bit-identical; only the delivered variance differs.

## 4. Relation to IMLHGP and probabilistic reframing

**Most likely heteroscedastic GP (MLHGP; Kersting, Plagemann, Pfaff & Burgard, ICML 2007, pp. 393–400).**
GP1 is fitted to the training data; at every *training* input a log noise
level is estimated from samples of GP1's predictive distribution; GP2 is
fitted to these log noise levels; a heteroscedastic GP is refitted with GP2's
noise predictions and the procedure is iterated in an EM-like fashion. The
authors note that, like hard EM, it is not guaranteed to improve the
likelihood and can oscillate.

**IMLHGP (Zhang & Ni, "Improved Most Likely Heteroscedastic Gaussian Process
Regression via Bayesian Residual Moment Estimator", IEEE Trans. Signal
Process. 68, 3450–3460, 2020, doi:10.1109/TSP.2020.2997940).** Same two-GP
scheme ("the first GP for recovering the unknown function and the second GP
for modeling the input-dependent noise"). The abstract states that MLHGP
pursues "an empirical estimate of the noise level which is provably biased in
most of local noise cases"; IMLHGP instead elicits "the approximately unbiased
noise estimate … from Bayesian residuals by the method of moments", avoids the
EM-like iteration and "requires only standard GP learnings to be performed
twice". Search-indexed excerpts indicate that the Bayesian residual treats the
residual at a training point as a random quantity, that the variants differ in
the order of the residual moment (IMLHGP2: second moment, i.e. squared
residual), and that a correction factor links the moment to the noise level.
The noise estimates are formed at the training inputs of GP1, i.e. in sample.

**Probabilistic reframing (Hernández-Orallo, "Probabilistic Reframing for
Cost-Sensitive Regression", ACM TKDD 8(4), art. 17, 2014,
doi:10.1145/2641758).** A crisp regression model is turned into a normal
conditional density whose mean is the crisp prediction; "lightweight
'enrichment' methods … produce good estimates of the conditional variance",
which are then used for an "instance-dependent optimisation of the expected
loss" (cost-sensitive reframing). Excerpts of the preprint (arXiv:1211.1043)
describe residual-based enrichment as a second, univariate regression of the
residuals on the predicted output, with residuals taken from a training or a
validation set.

**What this experiment is, and is not.** It is **not** a reproduction of
IMLHGP2. It shares the two-GP structure and the use of the squared residual,
but:

| | IMLHGP2 (Zhang & Ni) | This experiment |
|---|---|---|
| Residuals | at GP1's own training inputs (in sample) | on 15 days GP1 never saw (split sample) |
| Residual definition | Bayesian residual (accounts for GP1's posterior uncertainty), moment + correction factor | plain squared error `(y − μ1)²`, no correction factor |
| GP2 target | input-dependent **noise level** (aleatoric) | total conditional **mean squared prediction error** of the frozen GP1 (GP1 estimation error + residual error + squared conditional bias) |
| Final variance | in the MLHGP family, the GP2 noise estimate enters a heteroscedastic GP together with the latent posterior uncertainty (exact IMLHGP form not verified here) | GP2 mean only; GP1 latent variance, GP1 White Noise and GP2 posterior variance are not added |
| GP1 after stage 2 | the noise model feeds a heteroscedastic GP | GP1 frozen, mean unchanged |
| Targets | noisy observations | clean power-flow states; the "noise" is model and input-measurement error |

Conceptually the experiment is closest to Hernández-Orallo's residual-based
variance enrichment of a fixed point predictor, with two differences: the
second model conditions on the full measurement vector instead of the
predicted output, and the residuals come from held-out days by design.

**Verification limits.** The full texts of the two papers could not be
retrieved from this environment (network policy; direct fetches were not
permitted). The bibliographic data and the quoted phrases come from
search-engine excerpts of the abstracts and repository records (IEEE Xplore,
PolyU institutional repository, ACM Digital Library, arXiv) and of later
papers that restate the algorithms; details beyond them (the exact form of the Bayesian residual and the
correction factor, whether IMLHGP transforms the GP2 targets, the exact
IMLHGP predictive variance, which residual set Hernández-Orallo's experiments
used) are not claimed here.

## 5. Validation

| Check | Result |
|---|---|
| GP1 / residual / test days disjoint; GP1 + residual = 30 original training days; 61 original test days | pass |
| No test day in any development matrix | pass |
| Training rows of GP1, GP2 and Model A are exactly the rows of their own days (rebuilt and compared) | pass |
| Noise realizations: 15-day matrices equal the corresponding rows of the 30-day matrix (X, clean X, Y) | pass |
| ZI buses identified = 2, 15, 18, 38 and verified against the power flow (P = Q = 0 at all 8 736 steps) | pass |
| ZI P/Q inputs exactly 0 in every row of every dataset; all scalers map them to exactly 0 | pass |
| Physical measurements unchanged by the ZI treatment; |V| inputs noisy | pass |
| Bus order of GP1, GP2, residual targets and truth = layout order | pass |
| GP1 checkpoint unchanged after GP2 training; reloaded GP1 reproduces its residual-day predictions bit for bit | pass |
| All checkpoints match the hashes of the frozen record at test time; protocol hash unchanged | pass |
| Means of B and C bit-identical | pass |
| All predictive means/σ finite, all variances strictly positive | pass |
| GP2 mean ≤ 0 / floor active on test predictions: 7707 / 7707 of 251808 | reported |

Details: `validation/development_checks.json`, `validation/test_checks.json`.

## 6. Fitted models and development diagnostics (no test data)

| GP | rows | c | ℓ | w_i min | w_i median | w_i max | w_i at upper bound | LML | L-BFGS-B success |
|---|---|---|---|---|---|---|---|---|---|
| gp1_15days | 1440 | 9.241 | 36.98 | 0.0224 | 0.0287 | 0.0534 | 0 | 15843.8 | True |
| modelA_30days | 2880 | 10.67 | 35.42 | 0.0194 | 0.0238 | 0.0499 | 0 | 44874.2 | True |
| gp2_residual | 1440 | 0.939 | 2.069 | 1e-08 | 0.274 | 0.302 | 0 | -84189.9 | True |

`w_i` are in normalized units (fraction of the training variance of output `i`). For GP2, `w_i` close to 1 means that the squared residuals of bus `i` are almost pure noise for the GP (no learnable input dependence); its mean then stays near the bus's mean squared residual.

GP2 noise level over the 43 buses: min 1e-08, median 0.274, max 0.302.

Positivity of the GP2 mean on development inputs (the floor was fixed beforehand):

| inputs | predictions | m2 ≤ 0 | floor active | min m2 (p.u.²) |
|---|---|---|---|---|
| residual_days_in_sample_for_gp2 | 61920 | 279 | 283 | -1.86e-08 |
| gp1_days_out_of_sample_for_gp2 | 61920 | 1654 | 1654 | -5.1e-07 |

Development errors of GP1 on the residual days (out of sample for GP1), summarized over buses:

| buses | GP1 RMSE (1e-4 p.u.) | B RMS σ (1e-4 p.u.) | B RMS z | C RMS z (in-sample for GP2) | median over buses of max z / mean z |
|---|---|---|---|---|---|
| all 43 | 3.902 | 3.810 | 0.983 | 19.785 | 24.1 |
| unmeasured | 3.835 | 3.771 | 0.980 | 18.777 | 24.1 |
| measured | 4.051 | 3.900 | 0.990 | 21.936 | 23.5 |

![development](figures/development_gp2.png)

## 7. Test results (61 days, 5 856 timesteps × 43 buses)

### 7.1 Accuracy and proper scores

| buses | model | MAE | RMSE | bias | RMS σ | RMS z | NLPD | median NLPD | CRPS |
|---|---|---|---|---|---|---|---|---|---|
| all 43 | A | 2.870 | 4.041 | +0.116 | 3.693 | 1.094 | -6.4842 | -6.7995 | 2.0804 |
| all 43 | B | 2.939 | 4.176 | +0.246 | 3.798 | 1.076 | -6.4656 | -6.7777 | 2.1319 |
| all 43 | C | 2.939 | 4.176 | +0.246 | 3.787 | 272.721 | 37181.0698 | -6.7115 | 2.1612 |
| 30 unmeasured | A | 2.833 | 3.995 | +0.102 | 3.654 | 1.093 | -6.4873 | -6.8035 | 2.0574 |
| 30 unmeasured | B | 2.897 | 4.117 | +0.213 | 3.759 | 1.074 | -6.4700 | -6.7810 | 2.1047 |
| 30 unmeasured | C | 2.897 | 4.117 | +0.213 | 3.745 | 295.473 | 43644.7420 | -6.7163 | 2.1365 |
| 13 measured | A | 2.957 | 4.143 | +0.150 | 3.781 | 1.095 | -6.4770 | -6.7843 | 2.1334 |
| 13 measured | B | 3.037 | 4.308 | +0.320 | 3.886 | 1.081 | -6.4553 | -6.7633 | 2.1945 |
| 13 measured | C | 3.037 | 4.308 | +0.320 | 3.880 | 211.055 | 22264.9031 | -6.6992 | 2.2181 |

MAE, RMSE, bias, RMS σ and CRPS in 1e-4 p.u.; NLPD in nats per prediction (|V| in p.u.).

Sensitivity (predictions where the C floor is active removed for all models):

| buses | model | n | RMS z | NLPD |
|---|---|---|---|---|
| all 43 | A | 244101 | 1.101 | -6.4784 |
| all 43 | B | 244101 | 1.083 | -6.4598 |
| all 43 | C | 244101 | 1.501 | -6.0385 |
| 30 unmeasured | A | 169636 | 1.101 | -6.4807 |
| 30 unmeasured | B | 169636 | 1.083 | -6.4636 |
| 30 unmeasured | C | 169636 | 1.477 | -6.0809 |
| 13 measured | A | 74465 | 1.100 | -6.4731 |
| 13 measured | B | 74465 | 1.085 | -6.4513 |
| 13 measured | C | 74465 | 1.553 | -5.9419 |

### 7.2 Coverage and interval width

| buses | model | cov 50 % | cov 80 % | cov 90 % | cov 95 % | cov 99 % | width 50 % | width 90 % | width 95 % |
|---|---|---|---|---|---|---|---|---|---|
| all 43 | A | 0.5223 | 0.8083 | 0.8916 | 0.9338 | 0.9729 | 4.745 | 11.570 | 13.787 |
| all 43 | B | 0.5276 | 0.8155 | 0.8970 | 0.9377 | 0.9747 | 4.902 | 11.954 | 14.244 |
| all 43 | C | 0.4677 | 0.7384 | 0.8278 | 0.8768 | 0.9241 | 4.515 | 11.010 | 13.120 |
| 30 unmeasured | A | 0.5267 | 0.8117 | 0.8935 | 0.9347 | 0.9724 | 4.716 | 11.500 | 13.703 |
| 30 unmeasured | B | 0.5317 | 0.8195 | 0.8991 | 0.9387 | 0.9745 | 4.872 | 11.882 | 14.158 |
| 30 unmeasured | C | 0.4685 | 0.7372 | 0.8252 | 0.8732 | 0.9198 | 4.459 | 10.874 | 12.958 |
| 13 measured | A | 0.5123 | 0.8004 | 0.8872 | 0.9317 | 0.9739 | 4.811 | 11.733 | 13.981 |
| 13 measured | B | 0.5182 | 0.8062 | 0.8922 | 0.9354 | 0.9751 | 4.970 | 12.120 | 14.442 |
| 13 measured | C | 0.4657 | 0.7412 | 0.8338 | 0.8852 | 0.9341 | 4.644 | 11.325 | 13.495 |

Widths: mean width of the central interval in 1e-4 p.u.

![reliability](figures/reliability.png)

### 7.3 C vs B (and vs A): paired day-block bootstrap

| buses | comparison | metric | difference | 95 % CI low | 95 % CI high | P(boot < 0) |
|---|---|---|---|---|---|---|
| all 43 | C-B | nlpd | +37187.5353 | +29913.6621 | +46030.0239 | 0.000 |
| all 43 | C-B | crps | +0.0293 | +0.0217 | +0.0370 | 0.000 |
| all 43 | C-B | abs_log_rms_z | +5.5349 | +5.4424 | +5.6241 | 0.000 |
| all 43 | C-B | abs_coverage95_error | +0.0609 | +0.0553 | +0.0663 | 0.000 |
| all 43 | C-A | nlpd | +37187.5539 | +29913.6847 | +46030.0363 | 0.000 |
| all 43 | C-A | crps | +0.0808 | +0.0619 | +0.0991 | 0.000 |
| all 43 | C-A | abs_log_rms_z | +5.5190 | +5.4263 | +5.6094 | 0.000 |
| all 43 | C-A | abs_coverage95_error | +0.0570 | +0.0510 | +0.0630 | 0.000 |
| all 43 | B-A | nlpd | +0.0186 | +0.0065 | +0.0298 | 0.002 |
| all 43 | B-A | crps | +0.0515 | +0.0328 | +0.0705 | 0.000 |
| all 43 | B-A | abs_log_rms_z | -0.0159 | -0.0247 | -0.0068 | 0.997 |
| all 43 | B-A | abs_coverage95_error | -0.0039 | -0.0064 | -0.0014 | 0.995 |
| 30 unmeasured | C-B | nlpd | +43651.2120 | +34768.6086 | +54349.8659 | 0.000 |
| 30 unmeasured | C-B | crps | +0.0317 | +0.0237 | +0.0398 | 0.000 |
| 30 unmeasured | C-B | abs_log_rms_z | +5.6168 | +5.5197 | +5.7107 | 0.000 |
| 30 unmeasured | C-B | abs_coverage95_error | +0.0656 | +0.0597 | +0.0710 | 0.000 |
| 30 unmeasured | C-A | nlpd | +43651.2292 | +34768.6375 | +54349.8820 | 0.000 |
| 30 unmeasured | C-A | crps | +0.0790 | +0.0618 | +0.0956 | 0.000 |
| 30 unmeasured | C-A | abs_log_rms_z | +5.5997 | +5.5015 | +5.6926 | 0.000 |
| 30 unmeasured | C-A | abs_coverage95_error | +0.0616 | +0.0555 | +0.0675 | 0.000 |
| 30 unmeasured | B-A | nlpd | +0.0172 | +0.0053 | +0.0279 | 0.002 |
| 30 unmeasured | B-A | crps | +0.0473 | +0.0308 | +0.0639 | 0.000 |
| 30 unmeasured | B-A | abs_log_rms_z | -0.0171 | -0.0253 | -0.0083 | 0.997 |
| 30 unmeasured | B-A | abs_coverage95_error | -0.0040 | -0.0063 | -0.0015 | 0.992 |
| 13 measured | C-B | nlpd | +22271.3584 | +17477.3493 | +28149.7903 | 0.000 |
| 13 measured | C-B | crps | +0.0236 | +0.0162 | +0.0310 | 0.000 |
| 13 measured | C-B | abs_log_rms_z | +5.2747 | +5.1622 | +5.3711 | 0.000 |
| 13 measured | C-B | abs_coverage95_error | +0.0503 | +0.0444 | +0.0560 | 0.000 |
| 13 measured | C-A | nlpd | +22271.3802 | +17477.3641 | +28149.8150 | 0.000 |
| 13 measured | C-A | crps | +0.0848 | +0.0608 | +0.1084 | 0.000 |
| 13 measured | C-A | abs_log_rms_z | +5.2614 | +5.1454 | +5.3600 | 0.000 |
| 13 measured | C-A | abs_coverage95_error | +0.0466 | +0.0403 | +0.0529 | 0.000 |
| 13 measured | B-A | nlpd | +0.0217 | +0.0086 | +0.0344 | 0.001 |
| 13 measured | B-A | crps | +0.0612 | +0.0380 | +0.0855 | 0.000 |
| 13 measured | B-A | abs_log_rms_z | -0.0133 | -0.0234 | -0.0029 | 0.995 |
| 13 measured | B-A | abs_coverage95_error | -0.0037 | -0.0067 | -0.0009 | 0.995 |

Negative = left model better. CRPS in 1e-4 p.u.; `abs_log_rms_z` = |log RMS z|; `abs_coverage95_error` = |coverage95 − 0.95|. 2 000 resamples of the 61 test days (seed 20261208).

### 7.4 Per-bus calibration

| buses | model | mean |log RMS z| | min RMS z | max RMS z | mean |cov95 − 0.95| | min cov95 | max cov95 |
|---|---|---|---|---|---|---|---|
| all 43 | A | 0.089 | 1.064 | 1.125 | 0.0162 | 0.921 | 0.948 |
| all 43 | B | 0.073 | 1.026 | 1.122 | 0.0123 | 0.920 | 0.949 |
| all 43 | C | 5.433 | 142.137 | 595.705 | 0.0732 | 0.808 | 0.896 |
| 30 unmeasured | A | 0.089 | 1.064 | 1.125 | 0.0153 | 0.921 | 0.948 |
| 30 unmeasured | B | 0.071 | 1.026 | 1.122 | 0.0113 | 0.920 | 0.949 |
| 30 unmeasured | C | 5.488 | 142.137 | 595.705 | 0.0768 | 0.808 | 0.896 |
| 13 measured | A | 0.090 | 1.064 | 1.125 | 0.0183 | 0.927 | 0.936 |
| 13 measured | B | 0.077 | 1.042 | 1.122 | 0.0146 | 0.921 | 0.946 |
| 13 measured | C | 5.304 | 142.173 | 280.066 | 0.0648 | 0.875 | 0.896 |

Buses on which C beats B:

| buses | lower NLPD | lower CRPS | cov95 closer to 0.95 | RMS z closer to 1 | of |
|---|---|---|---|---|---|
| all 43 | 0 | 0 | 0 | 0 | 43 |
| 30 unmeasured | 0 | 0 | 0 | 0 | 30 |
| 13 measured | 0 | 0 | 0 | 0 | 13 |

![bus](figures/bus_calibration.png)

### 7.5 Daily calibration

| buses | model | mean |log daily RMS z| | days with RMS z in [0.8, 1.25] | min daily RMS z | max daily RMS z | min daily cov95 | Spearman(daily RMS σ, daily RMSE) | same, median over buses |
|---|---|---|---|---|---|---|---|---|
| all 43 | A | 0.154 | 0.754 | 0.736 | 1.722 | 0.785 | +0.195 | +0.193 |
| all 43 | B | 0.149 | 0.770 | 0.712 | 1.726 | 0.810 | +0.256 | +0.153 |
| all 43 | C | 5.465 | 0.000 | 105.559 | 622.811 | 0.741 | +0.312 | +0.154 |
| 30 unmeasured | A | 0.158 | 0.738 | 0.732 | 1.731 | 0.778 | +0.202 | +0.196 |
| 30 unmeasured | B | 0.154 | 0.787 | 0.711 | 1.734 | 0.804 | +0.259 | +0.154 |
| 30 unmeasured | C | 5.541 | 0.000 | 114.161 | 702.959 | 0.732 | +0.245 | +0.134 |
| 13 measured | A | 0.149 | 0.770 | 0.745 | 1.702 | 0.800 | +0.183 | +0.189 |
| 13 measured | B | 0.139 | 0.803 | 0.713 | 1.708 | 0.818 | +0.246 | +0.149 |
| 13 measured | C | 5.070 | 0.016 | 1.214 | 448.974 | 0.756 | +0.376 | +0.168 |

![daily](figures/daily_calibration.png)

### 7.6 Temporal variability of σ and relation to the realized error

| buses | model | median CV of σ | median P95/P5 of σ | median Spearman(σ, |e|) | min | max | buses with ρ > 0 | of |
|---|---|---|---|---|---|---|---|---|
| all 43 | A | 0.045 | 1.07 | +0.076 | +0.059 | +0.165 | 43 | 43 |
| all 43 | B | 0.050 | 1.09 | +0.050 | +0.032 | +0.177 | 43 | 43 |
| all 43 | C | 0.335 | 3.44 | +0.142 | +0.091 | +0.187 | 43 | 43 |
| 30 unmeasured | A | 0.045 | 1.07 | +0.074 | +0.059 | +0.165 | 30 | 30 |
| 30 unmeasured | B | 0.050 | 1.09 | +0.048 | +0.032 | +0.177 | 30 | 30 |
| 30 unmeasured | C | 0.334 | 3.44 | +0.147 | +0.091 | +0.187 | 30 | 30 |
| 13 measured | A | 0.046 | 1.07 | +0.076 | +0.068 | +0.159 | 13 | 13 |
| 13 measured | B | 0.051 | 1.09 | +0.052 | +0.038 | +0.171 | 13 | 13 |
| 13 measured | C | 0.339 | 3.46 | +0.139 | +0.091 | +0.172 | 13 | 13 |

![temporal](figures/temporal_variability.png)

### 7.7 Calibration curves (RMS predicted σ vs empirical RMSE)

| buses | curve | model | ENCE | per-bus mean ENCE | RMS σ top/bottom bin | RMSE top/bottom bin | min RMSE/RMS σ | max RMSE/RMS σ |
|---|---|---|---|---|---|---|---|---|
| all 43 | pooled | A | 0.092 | – | 2.88 | 3.00 | 1.042 | 1.152 |
| all 43 | within_bus | A | 0.104 | 0.108 | 1.11 | 1.56 | 0.944 | 1.346 |
| all 43 | pooled | B | 0.076 | – | 2.76 | 3.15 | 1.036 | 1.187 |
| all 43 | within_bus | B | 0.107 | 0.096 | 1.13 | 1.64 | 0.952 | 1.395 |
| all 43 | pooled | C | 0.314 | – | 7.00 | 2.59 | 0.978 | 2.643 |
| all 43 | within_bus | C | 0.272 | 4.692 | 4.61 | 1.78 | 0.927 | 2.409 |
| 30 unmeasured | pooled | A | 0.093 | – | 2.85 | 2.89 | 1.052 | 1.160 |
| 30 unmeasured | within_bus | A | 0.103 | 0.108 | 1.11 | 1.56 | 0.947 | 1.346 |
| 30 unmeasured | pooled | B | 0.074 | – | 2.73 | 3.04 | 1.018 | 1.163 |
| 30 unmeasured | within_bus | B | 0.105 | 0.096 | 1.12 | 1.63 | 0.949 | 1.376 |
| 30 unmeasured | pooled | C | 0.338 | – | 7.35 | 2.50 | 0.951 | 2.801 |
| 30 unmeasured | within_bus | C | 0.289 | 6.619 | 4.93 | 1.79 | 0.903 | 2.482 |
| 13 measured | pooled | A | 0.091 | – | 2.88 | 3.09 | 1.030 | 1.165 |
| 13 measured | within_bus | A | 0.105 | 0.107 | 1.12 | 1.56 | 0.940 | 1.345 |
| 13 measured | pooled | B | 0.077 | – | 2.76 | 3.31 | 1.027 | 1.233 |
| 13 measured | within_bus | B | 0.112 | 0.098 | 1.13 | 1.67 | 0.950 | 1.436 |
| 13 measured | pooled | C | 0.274 | – | 6.27 | 2.74 | 1.020 | 2.331 |
| 13 measured | within_bus | C | 0.240 | 0.246 | 4.03 | 1.74 | 0.987 | 2.280 |

`pooled`: all predictions of the scope in 10 equal-count bins of σ (mixes between-bus and temporal variation). `within_bus`: every bus binned into its own σ deciles, then pooled per decile (temporal information only). ENCE = mean over bins of |RMS σ − RMSE| / RMS σ.

Within-bus deciles, all buses (1e-4 p.u.):

| σ decile | A RMS σ | B RMS σ | C RMS σ | A RMSE | B RMSE | C RMSE |
|---|---|---|---|---|---|---|
| 1 | 3.612 | 3.700 | 1.309 | 3.451 | 3.539 | 3.154 |
| 2 | 3.622 | 3.713 | 2.390 | 3.573 | 3.711 | 3.395 |
| 3 | 3.630 | 3.722 | 2.913 | 3.428 | 3.542 | 3.487 |
| 4 | 3.637 | 3.731 | 3.266 | 3.652 | 3.615 | 3.751 |
| 5 | 3.646 | 3.742 | 3.528 | 3.721 | 3.757 | 3.908 |
| 6 | 3.658 | 3.755 | 3.746 | 4.143 | 4.240 | 4.180 |
| 7 | 3.673 | 3.773 | 3.931 | 4.030 | 4.129 | 4.575 |
| 8 | 3.694 | 3.799 | 4.175 | 4.177 | 4.242 | 4.542 |
| 9 | 3.733 | 3.848 | 4.583 | 4.447 | 4.635 | 4.581 |
| 10 | 4.005 | 4.170 | 6.041 | 5.390 | 5.818 | 5.603 |

![curves](figures/calibration_curves.png)

### 7.8 Matched-prediction analysis

Pairs of test timesteps of the same bus whose predicted means differ by at most `δ_i = 0.1 · RMSE_dev,i` (GP1's residual-day RMSE; development data). B and C share the pairs. Within a pair, 'high' is the member with the larger σ. Concordance = P(|e_high| > |e_low|) (0.5 = σ carries no information about which error is larger). Predicted ratio = √(Σσ²_high/Σσ²_low), realized ratio = √(Σe²_high/Σe²_low); a calibrated, informative σ has realized ≈ predicted > 1.

**all pairs**, all buses (pooled over buses; bus medians in the last columns):

| σ-ratio stratum | model | pairs | predicted ratio | realized ratio | concordance | buses | bus-median concordance | bus-median realized ratio |
|---|---|---|---|---|---|---|---|---|
| overall | A | 7166979 | 1.018 | 1.036 | 0.500 | 43 | 0.497 | 1.018 |
| [1, 1.1) | A | 7031350 | 1.013 | 1.030 | 0.498 | 43 | 0.496 | 1.016 |
| [1.1, 1.25) | A | 103829 | 1.144 | 1.234 | 0.582 | 43 | 0.581 | 1.176 |
| [1.25, 1.5) | A | 23601 | 1.330 | 1.327 | 0.584 | 43 | 0.547 | 1.003 |
| [1.5, 2) | A | 7164 | 1.622 | 1.017 | 0.558 | 43 | 0.548 | 0.976 |
| [2, inf) | A | 1035 | 2.099 | 1.878 | 0.825 | 37 | 0.625 | 1.226 |
| overall | B | 7199806 | 1.020 | 1.037 | 0.500 | 43 | 0.496 | 1.009 |
| [1, 1.1) | B | 7038200 | 1.015 | 1.031 | 0.498 | 43 | 0.494 | 1.008 |
| [1.1, 1.25) | B | 127295 | 1.142 | 1.129 | 0.545 | 43 | 0.546 | 1.031 |
| [1.25, 1.5) | B | 23365 | 1.342 | 1.464 | 0.711 | 43 | 0.735 | 1.390 |
| [1.5, 2) | B | 9581 | 1.619 | 1.495 | 0.635 | 43 | 0.602 | 0.962 |
| [2, inf) | B | 1365 | 2.140 | 1.574 | 0.469 | 38 | 0.268 | 0.436 |
| overall | C | 7182686 | 1.418 | 1.121 | 0.533 | 43 | 0.534 | 1.153 |
| [1, 1.1) | C | 1453447 | 1.048 | 1.023 | 0.506 | 43 | 0.507 | 1.025 |
| [1.1, 1.25) | C | 1631068 | 1.169 | 1.061 | 0.519 | 43 | 0.519 | 1.064 |
| [1.25, 1.5) | C | 1571217 | 1.357 | 1.124 | 0.535 | 43 | 0.532 | 1.114 |
| [1.5, 2) | C | 1206143 | 1.689 | 1.209 | 0.550 | 43 | 0.549 | 1.214 |
| [2, inf) | C | 1320811 | 3.143 | 1.248 | 0.558 | 43 | 0.560 | 1.313 |

**cross day pairs**, all buses (pooled over buses; bus medians in the last columns):

| σ-ratio stratum | model | pairs | predicted ratio | realized ratio | concordance | buses | bus-median concordance | bus-median realized ratio |
|---|---|---|---|---|---|---|---|---|
| overall | A | 7033844 | 1.018 | 1.036 | 0.500 | 43 | 0.497 | 1.018 |
| [1, 1.1) | A | 6900629 | 1.013 | 1.029 | 0.498 | 43 | 0.496 | 1.016 |
| [1.1, 1.25) | A | 101912 | 1.144 | 1.236 | 0.583 | 43 | 0.583 | 1.175 |
| [1.25, 1.5) | A | 23213 | 1.330 | 1.327 | 0.584 | 43 | 0.553 | 1.017 |
| [1.5, 2) | A | 7059 | 1.622 | 1.020 | 0.557 | 43 | 0.549 | 0.979 |
| [2, inf) | A | 1031 | 2.099 | 1.880 | 0.824 | 37 | 0.625 | 1.226 |
| overall | B | 7066322 | 1.020 | 1.037 | 0.500 | 43 | 0.496 | 1.010 |
| [1, 1.1) | B | 6907355 | 1.015 | 1.031 | 0.498 | 43 | 0.494 | 1.008 |
| [1.1, 1.25) | B | 125202 | 1.142 | 1.131 | 0.545 | 43 | 0.546 | 1.031 |
| [1.25, 1.5) | B | 22972 | 1.342 | 1.465 | 0.710 | 43 | 0.734 | 1.391 |
| [1.5, 2) | B | 9441 | 1.619 | 1.518 | 0.636 | 43 | 0.609 | 0.961 |
| [2, inf) | B | 1352 | 2.140 | 1.603 | 0.473 | 38 | 0.268 | 0.436 |
| overall | C | 7049618 | 1.419 | 1.122 | 0.533 | 43 | 0.534 | 1.153 |
| [1, 1.1) | C | 1424128 | 1.048 | 1.023 | 0.506 | 43 | 0.507 | 1.026 |
| [1.1, 1.25) | C | 1598642 | 1.169 | 1.061 | 0.519 | 43 | 0.519 | 1.066 |
| [1.25, 1.5) | C | 1542318 | 1.357 | 1.125 | 0.536 | 43 | 0.532 | 1.113 |
| [1.5, 2) | C | 1185454 | 1.689 | 1.209 | 0.551 | 43 | 0.549 | 1.216 |
| [2, inf) | C | 1299076 | 3.143 | 1.249 | 0.558 | 43 | 0.560 | 1.315 |

Overall, by scope (all pairs):

| buses | model | pairs | predicted ratio | realized ratio | concordance | bus-median concordance |
|---|---|---|---|---|---|---|
| all 43 | A | 7166979 | 1.018 | 1.036 | 0.500 | 0.497 |
| all 43 | B | 7199806 | 1.020 | 1.037 | 0.500 | 0.496 |
| all 43 | C | 7182686 | 1.418 | 1.121 | 0.533 | 0.534 |
| 30 unmeasured | A | 5079055 | 1.018 | 1.032 | 0.499 | 0.497 |
| 30 unmeasured | B | 5100904 | 1.020 | 1.034 | 0.499 | 0.496 |
| 30 unmeasured | C | 5085804 | 1.449 | 1.129 | 0.534 | 0.537 |
| 13 measured | A | 2087924 | 1.020 | 1.044 | 0.502 | 0.499 |
| 13 measured | B | 2098902 | 1.022 | 1.044 | 0.501 | 0.497 |
| 13 measured | C | 2096882 | 1.349 | 1.104 | 0.530 | 0.529 |

σ-ratio strata edges: 1, 1.1, 1.25, 1.5, 2, inf.

![matched](figures/matched_pairs.png)

### 7.9 Representative test days

Selected by rule (protocol §6.9): days with the minimum, median and maximum daily mean of the summed noisy measured P inputs (min load: day 37, median load: day 345, max load: day 12); buses chosen on development data: unmeasured largest dev rmse: 39, unmeasured smallest dev rmse: 29, measured largest dev rmse: 40.

![min_load](figures/representative_day_min_load.png)

![median_load](figures/representative_day_median_load.png)

![max_load](figures/representative_day_max_load.png)

### 7.10 Runtime

| item | seconds |
|---|---|
| Model A fit (30 days, 2 880 rows; shared warm start + per-output) | 85.7 |
| GP1 fit (15 days, 1 440 rows; shared warm start + per-output) | 17.9 |
| GP2 fit (15 residual days, 1 440 rows; shared warm start + per-output) | 75.9 |
| Training cost B (GP1) | 17.9 |
| Training cost C (GP1 + GP1 residual-day prediction + GP2) | 93.9 |
| Inference A (61 test days) | 2.1 |
| Inference B (GP1) | 0.4 |
| Inference C (GP1 + GP2 mean) | 0.8 |

4-vCPU cloud container, CPU only, float64. Training cost of C excludes the (small) GP1 prediction on the residual days, which is part of the development stage. Inference: 7-day batches as in the original pipeline.

## 8. Discussion

### 8.1 Is C better calibrated than B?

No. This holds at every level of aggregation the protocol defined:

- **Pooled, in all three bus scopes (§7.1–7.2).** C has the worse NLPD, CRPS, RMS z and 95 % coverage.
- **Paired day-block bootstrap (§7.3).** Every C − B interval lies on the unfavourable side of zero.
- **Per bus (§7.4).** C loses on all 43 buses for NLPD, CRPS, cov95 and RMS z.
- **Per day (§7.5).** Over all 43 buses, no test day has a daily RMS z of C inside [0.8, 1.25]; for B, 77 % of the days do.

Model B is a hard baseline. On the residual days, its RMS z per bus was already 0.92–1.09 (development note). On the test days, its pooled RMS z is 1.08 and its 95 % coverage 0.938.

The protocol therefore located any possible gain in the *input dependence* of the variance, not in its level. On average, GP2 reproduces the level: the RMS σ of C is 3.79·10⁻⁴ p.u., against 3.80·10⁻⁴ for B. So the failure lies in how GP2 distributes the variance over the inputs.

The CRPS penalty of C is small: +0.029·10⁻⁴ p.u., or 1.4 %. The NLPD and z-based penalties are large. The reason is that the CRPS depends on σ only weakly when σ is too small, while the log score diverges.

### 8.2 Mechanism 1: non-positive GP2 means and the floor

**What happens.**
- The GP2 mean is a linear smoother of the squared residuals, and nothing constrains its weights to be positive.
- The fit gives a short length scale (ℓ₂ = 2.07 in standardized units, against ℓ = 37 for GP1, on 35 non-constant inputs). With it, several strongly correlated neighbours receive weights that can sum to more than one.
- Most squared residuals lie far below their bus mean (heavy tails; max/mean 21–82 per bus). So the smoother overshoots below zero near small residuals.

**How often.** This was observed on the GP1 days before the test (2.7 %). On the test days it affects 3.06 % of the predictions, on every bus (1.2 %–10.4 %) and on every day. The most affected buses are 4, 6, 10, 13, 24 and 30, with 6–10 %. Their GP2 noise level sits at the lower bound, so their GP2 mean interpolates its training targets.

**What the floor does.** The pre-registered floor is v_floor,i = 10⁻⁸·s1,i². It keeps the variance strictly positive and finite, as the task required. It does not, and was not meant to, turn these predictions into sensible uncertainties. Their σ is about 2·10⁻⁷ p.u., three orders of magnitude below the typical error.

**Effect on the metrics.**
- **NLPD and RMS z.** The floored predictions dominate the mean NLPD (3.7·10⁴ nats) and the RMS z (273), as the development note predicted.
- **Coverage.** Practically none of them are covered (95 % coverage on them: 0.14 %).
- **The coverage gap, split up.** This is a descriptive breakdown, not pre-registered. The floored predictions account for 3.06 of the 6.1 points by which C's 95 % coverage falls short of B's. Without them, C covers 0.904 and B covers 0.937.

### 8.3 Mechanism 2: over-dispersion

The floor is not the only problem. Without the floored predictions, C is still overconfident: RMS z 1.50 against 1.08 for B, and NLPD −6.04 against −6.46 (§7.1 sensitivity). Below, the predicted spread is the ratio of RMS σ in the top to the bottom within-bus σ decile; the realized spread is the same ratio of the realized RMSE.

| model | predicted spread | realized spread |
|---|---|---|
| C | 4.61 | 1.78 |
| B | 1.13 | 1.64 |
| A | 1.11 | 1.56 |

So C's σ varies about three times as much, on a log scale, as the error it should track.

At the low end the effect is severe. C's lowest decile has an RMS σ of 1.31·10⁻⁴ p.u. against a realized RMSE of 3.15·10⁻⁴. At the top end C is slightly conservative: RMS σ 6.04·10⁻⁴ against RMSE 5.60·10⁻⁴. 65 % of C's variances lie below B's.

Variability that is only weakly tied to the error raises E[e²/σ²] even when E[σ²] is right. By Jensen's inequality, E[1/σ²] ≥ 1/E[σ²]. This is why z-based and log scores penalise C, although its average variance level is correct.

The same picture shows in the reliability diagram and the calibration curves. C's pooled ENCE is 0.31, against 0.08 for B; within buses it is 0.27 against 0.11.

### 8.4 Does GP2's σ carry real information?

Partly, yes. This is the favourable side of the result.

- **Ranking (§7.6).** The within-bus Spearman correlation between σ and |error| is positive for all models on all buses. Its median is 0.142 for C, against 0.050 for B and 0.076 for A. C is higher than B on 34 of 43 buses. The exceptions are buses 35–43, where B's correlation (0.12–0.18) is at least as high as C's.
- **Decile sorting (§7.7).** C's σ deciles sort the realized error slightly better than B's: realized spread 1.78 against 1.64.
- **Matched means (§7.8).** This is the most direct test, because at equal means only σ can explain a difference in error.
  - Among timestep pairs of the same bus with |Δμ| ≤ 0.1·RMSE_dev, the larger σ_C points to the larger error in 53.3 % of pairs. For both B and A it is 50.0 %.
  - The realized error ratio rises monotonically over C's σ-ratio strata: 1.02, 1.06, 1.12, 1.21, 1.25.
  - The concordance rises with it: 0.506 to 0.558.
  - Cross-day pairs give the same numbers. So this is not just neighbouring timesteps sharing both a σ and an error.
- **Daily level.** The correlation across days between daily RMS σ and daily RMSE is 0.31 for C, against 0.26 for B and 0.20 for A, pooled over buses. The bus medians are 0.15 for B and C and 0.19 for A.

The information is weak, however, and its magnitude is exaggerated. In the top stratum (σ ratio ≥ 2), C predicts an RMS error ratio of 3.14 against a realized 1.25. For C, the overall predicted ratio is 1.42 against a realized 1.12.

**Answer to the question.** GP2 gives *some* genuinely informative input dependence. Most of its variability, however, is not matched by variation in the error. The net effect is worse calibration and worse proper scores. GP2 adds more variability than information.

Model B's σ shows the converse problem. It is almost constant within a bus (CV 0.05; 98 % of its matched pairs have a σ ratio below 1.1), and it under-represents an input dependence of the error that does exist: predicted spread 1.13 against realized 1.64. B's rare large σ ratios are not reliable signals. In its top stratum the bus-median concordance is 0.27.

### 8.5 Why GP2 behaves this way (interpretation, not tested here)

1. **The targets are noisy.** A single squared residual is a one-sample estimate of a variance. For a Gaussian error, its coefficient of variation is already √2, and the observed heavy tails make it larger. A GP with a Gaussian likelihood on raw z is a weak estimator of E[z | x] at the available sample size: 15 days, 1 440 timesteps per bus.
2. **The type-II ML length scale is short.** With ℓ₂ = 2.07 the fit explains z through local, temporally autocorrelated structure instead of smoothing it. 15 buses end at or near the noise lower bound and interpolate their training targets: in-sample RMS z of C = 1.000. This is the classic route from in-sample fit to out-of-sample over-dispersion.
3. **Nothing enforces positivity.** MLHGP models the logarithm of the noise level. IMLHGP derives its targets from Bayesian residuals with a correction factor. Both design choices bear on exactly these failure modes. The task specified raw squared errors and a safeguard instead of a transformation, so whether a log transform, a positive likelihood, or more residual data would remove the problem is **not tested** here. Testing it would need a new protocol and, ideally, test data not examined before.

### 8.6 Conditional bias

GP2's target estimates E[(y − μ₁)² | x] = Var(y | x) + b(x)², with b(x) = E[y − μ₁ | x]. A model that is biased at some operating points therefore receives a larger variance there, by design. That is the intended behaviour for a total prediction-error model.

The Gaussian N(μ₁, v_C) is then only a second-moment approximation of an error distribution that is not centred. It matches E[e²] but not the location or the shape. The pooled bias is small: +0.25·10⁻⁴ p.u. against an RMSE of 4.18·10⁻⁴, so b² is below 0.4 % of the MSE when pooled. Conditional bias at particular operating points can be larger.

With one noise realization per timestep, Var and b² cannot be separated, and this experiment does not try. Bias is not needed to explain either failure mechanism above.

### 8.7 Cost of the split: A vs B

Training GP1 on 15 instead of 30 days, with the same architecture, costs accuracy:

- **RMSE:** 4.18 against 4.04·10⁻⁴ p.u. (+3.3 %).
- **CRPS:** +0.052·10⁻⁴ p.u. (+2.5 %).
- **NLPD:** +0.019 nats.

All three intervals exclude 0. Calibration moves slightly the other way: B's |log RMS z| and |cov95 − 0.95| are lower than A's, and these intervals also exclude 0. The second stage must earn back the accuracy lost to the split through better uncertainty. Here it does not: C is also worse than A on every metric, and every C − A interval lies on the unfavourable side of zero.

### 8.8 Measured vs unmeasured buses

The pattern is the same in both groups:

- **Pooled RMS z of C:** 295 at the unmeasured and 211 at the measured buses.
- **95 % coverage of C:** 0.873 (unmeasured) and 0.885 (measured).
- **Matched-pair concordance of C:** 0.534 and 0.530.

Nothing in the results suggests that GP2 helps specifically where no measurement is available.

### 8.9 Runtime

Training (4-vCPU CPU, float64):

| model | training time |
|---|---|
| GP1 | 17.9 s |
| GP2 | 75.9 s (of which 72.8 s per-output noise optimisation) |
| Model A | 85.7 s |

The two-stage scheme (93.8 s) thus takes about as long as fitting the 30-day model.

Inference for 5 856 timesteps × 43 buses:

| model | inference time |
|---|---|
| B | 0.37 s |
| C | 0.75 s (GP1 + GP2) |
| A | 2.09 s (twice the training set) |

Computational cost is not an obstacle for the method. Its uncertainty quality is.

## 9. Limitations

- **The test evaluation is exploratory.** The 61 winter test days had been examined in earlier experiments of this repository. The protocol was fixed and committed before any test prediction of this experiment was computed. No test result was used to train, tune or adjust anything. Still, the choice of setting (winter, |V|, this network and placement) was made with knowledge of these data. A confirmatory test would need data that has not been examined before.
- **One configuration only.** This covers one season, one quantity (|V|), one network, one sensor placement and one noise realization per timestep. The GP2 kernel, the target (raw squared error) and the safeguard were fixed by the task. The negative result applies to this specification. It does not apply to residual-variance modelling in general: log targets, positive likelihoods, other kernels or more residual data were deliberately not tried.
- **Small residual set.** GP2 learns from 15 days (1 440 timesteps per bus), and each target is a single squared error. That is little information about a conditional second moment, especially with heavy tails. Using 15 days for GP2 also costs GP1 accuracy (§8.7). The experiment cannot say whether a different allocation between GP1 and GP2 days would change the conclusion; the allocation was fixed by the task.
- **The Gaussian predictive distribution is a working approximation.** All scores assume N(μ₁, v). The squared residuals are heavy-tailed, so the actual error distribution has heavier tails than a Gaussian with the same variance. This affects all three models, and the coverage at 99 % shows it: A 0.973, B 0.975. The conditional-bias part of v_C (§8.6) also makes a centred Gaussian an approximation.
- **The NLPD of C is dominated by the floor.** The pooled mean NLPD of C mostly measures how many predictions are floored, and how far, not the quality of its other predictions. That is why the pre-registered sensitivity analysis, the median NLPD, the CRPS and the rank-based analyses are reported alongside it. The floor level comes from a numerical bound; it is not a tuned uncertainty. A larger floor would improve C's NLPD, but choosing it after seeing the test results would be a post-hoc calibration.
- **Dependent observations.** Timesteps within a day are strongly autocorrelated. The bootstrap therefore resamples whole days, and the matched-pair analysis also reports cross-day pairs. The 61 days come from one winter (two calendar segments). Pair counts in §7.8 are in the millions, but these pairs are not independent. The concordances are descriptive and carry no test statistic.
- **Literature check.** The full texts of Zhang & Ni (2020) and Hernández-Orallo (2014) could not be retrieved from this environment. §4 relies on abstracts, repository records and excerpts. Details such as IMLHGP's exact correction factor and predictive variance are therefore not claimed. The comparison to IMLHGP2 is structural, not numerical.
- **Runtime.** The timings come from a single run on a shared 4-vCPU cloud container. They indicate orders of magnitude, not benchmarks.

## 10. Deviations from the protocol

No change was made to the method, the split, the models, the safeguard or the evaluation plan after the protocol was committed (`PROTOCOL.md`, commit `96fe5d0`, SHA-256 recorded in `frozen_record.json` and verified by the test stage). The development observations were written down before the test stage (`development/DEVELOPMENT_NOTE.md`). They anticipated the floor problem, and the protocol was deliberately left unchanged (see the decision there).

Procedural points, stated for completeness:

1. **Code state of the development run.**
   - The development stage ran from the experiment code before it was committed. The new package files were still untracked at commit `96fe5d0`.
   - `frozen_record.json` therefore records commit `96fe5d0` with `git_dirty = false`, because the dirty check ignores untracked files.
   - The code and the frozen development outputs were committed together in `4a42da6`, before the test stage ran.
   - The development outputs (checkpoints) are protected by the SHA-256 hashes in the frozen record. The test stage and `tests/test_two_stage.py` verify those hashes.
2. **Code fixes before the test stage** (test-stage and evaluation code only; none touches the development code path or a fitted model):
   - the matched-pair window search was corrected at floating-point boundaries, an error found by the brute-force unit test;
   - a broken line was removed from `run_test`.
3. **Fixes after the test stage** (presentation only; no prediction or metric was recomputed):
   - **Report crash.** Report generation first failed on an integer format applied to float values (`report._fmt`). It was fixed, and the report was rebuilt from the exported files with `--stage report`.
   - **Manifest.** `rebuild_presentation` now refreshes the file list in `manifest.json`.
   - **Figures.** The log-axis ticks of two figures were changed so that labels no longer overlap.
4. **Erratum in the development note.** Point 2 of `DEVELOPMENT_NOTE.md` says GP2's length scale acts on "~39 standardized input dimensions". The correct number is **35** non-constant inputs; the 43 input columns include 8 constant known-zero columns. The note is left unchanged as a pre-test record. The error has no consequence.
5. **Validation table (§5).** The "pass" entries are written by the report generator. Each corresponds to a check that raises an exception in the pipeline, so the run would have stopped if it had failed. The values are recorded in `validation/development_checks.json` and `validation/test_checks.json`. The hash checks run when the frozen record is loaded, and again in the results tests.
6. **Additional descriptive numbers.** §8 adds descriptive breakdowns that are not in the pre-registered plan, all computed from the exported test arrays:
   - 95 % coverage with floored predictions excluded;
   - the share of C's variances below B's;
   - the floor rate per bus;
   - the comparison of within-bus Spearman correlations bus by bus.

   They serve only to explain the pre-registered results and were not used for any decision.

## 11. Reproduction and files

```bash
.venv/bin/python scripts/run_two_stage_experiment.py --stage development
```

```bash
.venv/bin/python scripts/run_two_stage_experiment.py --stage test
```

```bash
.venv/bin/python -m pytest tests/test_two_stage.py
```

| Path | Content |
|---|---|
| `frozen_record.json` | split, ZI buses, input columns, checkpoint hashes, variance floors, matching tolerances, selected buses (written before the test stage) |
| `checkpoints/` | GP1, Model A and GP2 checkpoints (shared warm-start and per-output models) |
| `predictions/test_predictions.npz`, `.parquet` | truth, means, variances of A, B, C, raw GP2 mean, floor flags |
| `predictions/development_arrays.npz` | residual-day GP1 predictions, squared residuals, GP2 in-sample means |
| `metrics/` | pooled, reliability, per-bus, daily, bootstrap, temporal, calibration-curve and matched-pair tables, runtime |
| `models/` | hyperparameters, per-output noise levels, optimization logs of GP1, Model A, GP2 |
| `development/` | development diagnostics (residual days and GP1 days only) |
| `zero_injection/`, `split/`, `validation/` | ZI inventory and checks, day table, validation records |
| `figures/` | all figures of this report |
