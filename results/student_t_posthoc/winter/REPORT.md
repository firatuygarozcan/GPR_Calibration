# Post-hoc Student-t predictive distribution for the 15-day GPR (winter |V|)

Branch `experiment/student-t-posthoc` · protocol `results/student_t_posthoc/PROTOCOL.md` (SHA-256 `adf9352aac9d…`) · parameters frozen at commit `39e8a9b` · test stage run at commit `9d836b5`.

**Status: exploratory.** The 61 test days were examined in earlier experiments, and Model B's coverage pattern on them motivated this experiment (see Section 8).

## 1. Summary

- **Question.** Does a Student-t predictive distribution, built after training from the frozen GPR's mean and standard deviation, improve the probabilistic predictions? A Gaussian with an optimized global scale (G_c) separates the effect of the distribution's shape from the effect of rescaling.
- **Learned on the 15 calibration days.** G_c: c = 0.9828. T: ν = 7.298, scale multiplier k = 0.8327, so the Student-t scale is 0.833σ but its predictive SD is 0.9773σ.
- **Accuracy is unchanged.** All three use the same mean: MAE 2.9394, RMSE 4.1756 and bias +0.2457 (1e-4 p.u.) are identical; this is checked.
- **NLPD improves, and the gain is from the shape.** T − G = -0.0424 [-0.0665, -0.0233] nats and T − G_c = -0.0455 [-0.0714, -0.0249] nats (95 % day-block bootstrap). T is better on all 43 buses and on 49/61 days. Rescaling alone makes NLPD slightly worse: G_c − G = +0.0031 [+0.0008, +0.0056].
- **The NLPD gain comes from the tail.** The 1.5 % of test predictions with |z| > 3 contribute -0.0443 nats to the pooled T − G difference of -0.0424; the other 98.5 % together contribute +0.0019 (post-hoc decomposition).
- **No CRPS effect.** T − G = +0.0008 [-0.0021, +0.0038] × 1e-4 p.u. On the measured buses T is slightly worse: +0.0034 [+0.0006, +0.0063].
- **Coverage: better 99 % tail, worse central intervals.** At 99 %: T 98.3 %, G 97.5 %. At 50 %: T 47.4 %, G 52.8 %. MACE: T 0.0168, G 0.0147, G_c 0.0138; none of the differences is significant.
- **Verdict.** The pre-registered criterion "T genuinely improves over both G and G_c" is **not met**: the NLPD condition holds, the MACE condition does not.
- **Why.** The standardized test errors are larger and more heavy-tailed than on the calibration days: RMS z 1.076 vs 0.983, excess kurtosis 3.94 vs 2.51. T corrects the calibration-day shape, which on the test days removes an error cancellation that had flattered G at the central levels (Section 7).
- **Ranking cannot change.** Both parameters are shared, so every model's SD is a constant times σ. The ordering of uncertainties over time and buses is identical for G, G_c and T (per-bus Spearman(SD, |error|) median 0.050). A shared post-hoc distribution cannot improve temporal uncertainty ranking.

## 2. Setup, reuse and verification

- Model B of `experiment/two-stage-residual-gp` (commit `57963f4`): the frozen 15-day GPR (GP1), shared RBF kernel (length scale 36.98) with per-output learned White Noise. σ² is its raw predictive variance (latent variance + White Noise).
- Winter |V| at all 43 non-reference buses; 15 GP1 training days, 15 calibration days and 61 test days, listed in the protocol; original sensor placement (13 measured buses) and noise realizations; P/Q at buses 2, 15, 18 and 38 are exact zeros (verbatim `zero_injection.py` from `e902c52`).
- No GPR training, kernel optimization, GP2, feature search, Student-t likelihood training, or earlier calibration or heteroscedasticity method.

Integrity and compatibility checks (`inputs/provenance.json`, `validation/`), all passed:

| check | result |
|---|---|
| checkpoint SHA-256 = source frozen record; frozen record SHA-256 = source manifest | True |
| split, sensor placement, bus order, checkpoint targets identical to source | True |
| zero-injection module verbatim; known-zero input columns exactly 0 | True |
| calibration and test inputs rebuilt: columns, row order, targets bit-identical | True |
| checkpoint reproduces stored means and variances (max abs. / rel. difference) | 0 / 0 (bit-identical) |
| G reproduces the source Model B pooled metrics (rel. tol. 1e-9) | True (27 values) |
| means, MAE, RMSE, bias identical across G, G_c, T | True |

## 3. Method

With z = (y − μ)/σ, where μ and σ are the GPR predictive mean and SD (Rasmussen & Williams, 2006):

| model | predictive distribution | scale | predictive SD |
|---|---|---|---|
| G (original GPR) | N(μ, σ²) | σ | σ |
| G_c (rescaled Gaussian) | N(μ, (cσ)²) | cσ | cσ |
| T (post-hoc Student-t) | t_ν(μ, (kσ)²) | kσ | kσ·√(ν/(ν−2)) |

The location-scale Student-t density is

    p(y) = Γ((ν+1)/2) / [Γ(ν/2) √(νπ) kσ] · [1 + ((y−μ)/(kσ))² / ν]^(−(ν+1)/2)

- **Scale is not SD.** The scale kσ sets the width of the core. The SD, kσ·√(ν/(ν−2)), exists only for ν > 2 and exceeds the scale because of the heavy tails. Here the scale is 0.833σ and the SD 0.977σ: T is narrower than G in the core and wider in the tails. Its central interval half-width is t_ν quantile × kσ (for example 0.876× G's width at 50 % and 1.116× at 99 %).
- **Interpretation.** The Student-t is a Gaussian scale mixture: y | λ ~ N(μ, k²σ²/λ) with λ ~ Gamma(ν/2, rate ν/2) (Andrews & Mallows, 1974). It treats σ as correct only up to a random factor, which produces occasional large errors. This is the robust-regression motivation (Lange, Little & Taylor, 1989) and the Student-t likelihood of robust GPs (Vanhatalo, Jylänki & Vehtari, 2009; Jylänki, Vanhatalo & Vehtari, 2011). Here it is used only as a post-hoc predictive distribution, not as a training likelihood; the GPR is unchanged.
- **Estimation (calibration days only, 61 920 predictions, all buses pooled, equal weights).** c² = mean(z²), the minimizer of the mean Gaussian NLPD. (ν, k) minimize the mean Student-t NLPD, mean[−log f_ν(z/k) + log k] + const, with L-BFGS-B over (log(ν−2), log k), an analytic gradient, bounds ν ∈ [2.001, 1000] and k ∈ [0.01, 100], and start ν = 8, k = 1. A profile over ν (k re-optimized) checks that the optimum is global. This is variance recalibration by likelihood on a held-out set (cf. Levi et al., 2022), extended by one shape parameter.
- **Cross-validation.** Leave one calibration day out (15 folds); it assesses generalization and does not select a model. The final parameters are fitted on all 15 days.
- **Scores.** NLPD; CRPS, with the closed form for the Student-t of Jordan, Krüger & Lerch (2019), checked against numerical integration in the unit tests; central-interval coverage and width (Gaussian 95 % multiplier 1.96, as in the repository); MACE = mean |coverage − nominal| over 50/80/90/95/99 %. NLPD and CRPS are proper scoring rules (Gneiting & Raftery, 2007); calibration is assessed with PIT and reliability diagrams (Gneiting, Balabdaoui & Raftery, 2007; Kuleshov, Fenner & Ermon, 2018).
- **Uncertainty of differences.** Paired day-block bootstrap over the 61 test days (2000 replicates, seed 20261208), 95 % percentile intervals.

## 4. Calibration stage (calibration days only)

| model | family | scale multiplier | ν | predictive SD multiplier |
|---|---|---|---|---|
| G | Gaussian | 1 | – | 1 |
| G_c | Gaussian | 0.9828 | – | 0.9828 |
| T | Student-t | 0.8327 | 7.298 | 0.9773 |

The fit converged in 10 iterations (gradient norm 4.8e-07, no bound active). On the ν profile no grid point beats the optimum; the profile is flat near the optimum (ν = 5–10 within 0.0022 nats) and rises towards both ν → 2 and the Gaussian limit (+0.0238 nats at ν = 1000).

| calibration days | model | NLPD | CRPS (1e-4) | cov. 50 % | cov. 99 % | MACE | RMS e/SD |
|---|---|---|---|---|---|---|---|
| held out (LODO CV) | G | -6.5588 | 1.9964 | 54.9 | 98.5 | 0.0223 | 0.983 |
| held out (LODO CV) | G_c | -6.5564 | 1.9962 | 54.3 | 98.4 | 0.0183 | 1.003 |
| held out (LODO CV) | T | -6.5810 | 1.9942 | 49.2 | 98.9 | 0.0044 | 1.008 |
| in sample (final) | G | -6.5588 | 1.9964 | 54.9 | 98.5 | 0.0223 | 0.983 |
| in sample (final) | G_c | -6.5591 | 1.9953 | 54.2 | 98.4 | 0.0185 | 1.000 |
| in sample (final) | T | -6.5836 | 1.9933 | 49.2 | 99.0 | 0.0044 | 1.006 |

Held out, T beats G and G_c in NLPD on 10 and 10 of 15 days (losses against G_c on days 13, 338, 344, 350, 357). Fold parameters are stable: ν 6.81–8.05, k 0.821–0.845, c 0.959–0.995. On these days G shows a pure shape error (over-coverage at 50 %, under-coverage at 99 %, RMS e/SD ≈ 1), and T removes it (held-out MACE 0.0044 vs 0.0223).

![calibration stage](figures/calibration_stage.png)

## 5. Test results (61 days, 5 856 timesteps × 43 buses)

### 5.1 Pooled scores, coverage and widths (all 43 buses)

| model | NLPD | median NLPD | CRPS (1e-4) | RMS e/SD | MACE | MAE (1e-4) | RMSE (1e-4) |
|---|---|---|---|---|---|---|---|
| G: Gaussian GPR (original) | -6.4656 | -6.7777 | 2.1319 | 1.076 | 0.0147 | 2.9394 | 4.1756 |
| G_c: Gaussian, global scale | -6.4625 | -6.7872 | 2.1316 | 1.095 | 0.0138 | 2.9394 | 4.1756 |
| T: Student-t | -6.5080 | -6.7918 | 2.1327 | 1.101 | 0.0168 | 2.9394 | 4.1756 |

| model | cov. 50 % | cov. 80 % | cov. 90 % | cov. 95 % | cov. 99 % | width 50 % (1e-4) | width 80 % (1e-4) | width 90 % (1e-4) | width 95 % (1e-4) | width 99 % (1e-4) |
|---|---|---|---|---|---|---|---|---|---|---|
| G | 52.8 | 81.5 | 89.7 | 93.8 | 97.5 | 4.90 | 9.31 | 11.95 | 14.24 | 18.72 |
| G_c | 52.0 | 80.8 | 89.2 | 93.5 | 97.3 | 4.82 | 9.15 | 11.75 | 14.00 | 18.40 |
| T | 47.4 | 77.9 | 88.3 | 93.7 | 98.3 | 4.29 | 8.53 | 11.40 | 14.19 | 20.89 |

### 5.2 Paired differences (95 % day-block bootstrap intervals)

| scope | difference | NLPD (nats) | CRPS (1e-4 p.u.) | MACE |
|---|---|---|---|---|
| all buses | T - G | -0.0424 [-0.0665, -0.0233] | +0.0008 [-0.0021, +0.0038] | +0.0021 [-0.0137, +0.0144] |
| all buses | T - G_c | -0.0455 [-0.0714, -0.0249] | +0.0011 [-0.0013, +0.0035] | +0.0030 [-0.0106, +0.0125] |
| all buses | G_c - G | +0.0031 [+0.0008, +0.0056] | -0.0002 [-0.0008, +0.0004] | -0.0009 [-0.0032, +0.0022] |
| unmeasured | T - G | -0.0468 [-0.0719, -0.0272] | -0.0003 [-0.0033, +0.0029] | -0.0013 [-0.0179, +0.0122] |
| unmeasured | T - G_c | -0.0498 [-0.0765, -0.0285] | +0.0001 [-0.0023, +0.0026] | -0.0003 [-0.0148, +0.0108] |
| unmeasured | G_c - G | +0.0030 [+0.0007, +0.0056] | -0.0004 [-0.0010, +0.0002] | -0.0010 [-0.0033, +0.0017] |
| measured | T - G | -0.0324 [-0.0560, -0.0142] | +0.0034 [+0.0006, +0.0063] | +0.0099 [-0.0032, +0.0183] |
| measured | T - G_c | -0.0356 [-0.0609, -0.0160] | +0.0032 [+0.0009, +0.0055] | +0.0103 [-0.0011, +0.0146] |
| measured | G_c - G | +0.0033 [+0.0011, +0.0056] | +0.0002 [-0.0004, +0.0008] | -0.0004 [-0.0027, +0.0040] |

Negative = first model better. T − G_c is the shape effect; G_c − G is the rescaling effect.

### 5.3 Measured and unmeasured buses

| scope | model | NLPD | median NLPD | CRPS (1e-4) | cov. 50 % | cov. 95 % | cov. 99 % | MACE |
|---|---|---|---|---|---|---|---|---|
| unmeasured | G | -6.4700 | -6.7810 | 2.1047 | 53.2 | 93.9 | 97.4 | 0.0158 |
| unmeasured | G_c | -6.4670 | -6.7914 | 2.1043 | 52.5 | 93.6 | 97.3 | 0.0148 |
| unmeasured | T | -6.5169 | -6.8108 | 2.1044 | 47.8 | 93.8 | 98.2 | 0.0145 |
| measured | G | -6.4553 | -6.7633 | 2.1945 | 51.8 | 93.5 | 97.5 | 0.0123 |
| measured | G_c | -6.4520 | -6.7677 | 2.1948 | 51.1 | 93.2 | 97.4 | 0.0119 |
| measured | T | -6.4876 | -6.7263 | 2.1979 | 46.4 | 93.5 | 98.4 | 0.0222 |

The shape effect on NLPD is larger on the unmeasured buses (-0.0498) than on the measured buses (-0.0356). On the measured buses T has a worse median NLPD, a significantly worse CRPS and the largest MACE. Their standardized errors are slightly larger (RMS z 1.081 vs 1.074) and less heavy-tailed (excess kurtosis 3.32 vs 4.23), so T's narrower core costs more there and its heavier tails gain less.

### 5.4 Per-bus and daily calibration

| units | comparison | T better: NLPD | T better: CRPS | T better: MACE |
|---|---|---|---|---|
| buses: all | T vs G | 43/43 | 30/43 | 24/43 |
| buses: all | T vs G_c | 43/43 | 30/43 | 23/43 |
| buses: unmeasured | T vs G | 30/30 | 22/30 | 19/30 |
| buses: unmeasured | T vs G_c | 30/30 | 22/30 | 18/30 |
| buses: measured | T vs G | 13/13 | 8/13 | 5/13 |
| buses: measured | T vs G_c | 13/13 | 8/13 | 5/13 |
| days | T vs G | 49/61 | 32/61 | 32/61 |
| days | T vs G_c | 47/61 | 30/61 | 31/61 |

Daily medians (all buses): coverage 50 % — G 52.9 %, T 47.1 %; coverage 99 % — G 98.4 %, T 99.1 %; MACE — G 0.0332, T 0.0265. Daily coverage at 50 % ranges from 33.8 to 65.3 % for G across days, far more than the differences between models; this day-to-day variation is what a shared post-hoc distribution cannot remove.

![per-bus results](figures/bus_calibration.png)

![daily results](figures/daily_calibration.png)

### 5.5 Standardized residuals and tails

| day set | mean z | RMS z | skewness | excess kurtosis | bus-median excess kurtosis | max \|z\| |
|---|---|---|---|---|---|---|
| calibration (15 days) | -0.051 | 0.983 | -0.52 | 2.51 | 1.49 | 9.5 |
| test (61 days) | -0.062 | 1.076 | -0.90 | 3.94 | 4.56 | 11.3 |

| q | observed P(\|z\| > q) | G | G_c | T | observed / T |
|---|---|---|---|---|---|
| 1 | 0.29351 | 3.17e-01 | 3.09e-01 | 0.26732 | 1.10 |
| 2 | 0.05864 | 4.55e-02 | 4.19e-02 | 0.04593 | 1.28 |
| 3 | 0.01492 | 2.70e-03 | 2.27e-03 | 0.00812 | 1.84 |
| 4 | 0.00516 | 6.33e-05 | 4.70e-05 | 0.00174 | 2.96 |
| 5 | 0.00163 | 5.73e-07 | 3.63e-07 | 0.00046 | 3.54 |

T predicts the tail far better than either Gaussian (at |z| > 4: 82× under-predicted by G, 3.0× by T), but the test tails are heavier and more negatively skewed than ν = 7.3 implies. PIT mean absolute deviation from uniform (20 bins): G 0.0069, G_c 0.0065, T 0.0056; the lowest PIT bin holds 7.7 % for T (5 % expected), reflecting the negative skew (truth below the mean).

NLPD contribution by |z| on the test days (post hoc, descriptive; contributions sum to the pooled difference):

| \|z\| range | share of predictions | T − G | T − G_c | G_c − G |
|---|---|---|---|---|
| [0, 1) | 70.65 % | -0.0505 | -0.0417 | -0.0088 |
| [1, 2) | 23.49 % | +0.0477 | +0.0438 | +0.0040 |
| [2, 3) | 4.37 % | +0.0046 | +0.0010 | +0.0036 |
| [3, 5) | 1.33 % | -0.0228 | -0.0259 | +0.0030 |
| [5, inf) | 0.16 % | -0.0215 | -0.0227 | +0.0012 |

![tails](figures/tails.png)

![PIT](figures/pit.png)

### 5.6 Reliability

G over-covers central intervals by up to 3.0 points (levels below 0.85) and under-covers the outer ones (down to -1.6 points): an S-shaped shape error. T under-covers at every level, by 0.2 to 2.9 points, largest in the middle. This is what a too-small scale produces; the remaining shape mismatch is in the far tail (Section 5.5). G_c moves G slightly down at all levels.

![reliability](figures/reliability.png)

### 5.7 Ranking

Every model's SD is a constant times σ (G 1, G_c 0.9828, T 0.9773; checked to 1e-12), and so is every interval half-width. Per-bus Spearman(SD, |error|): median 0.050, range 0.032–0.177, identical for all three. The GPR's σ ranks the size of its errors over time only weakly, and no shared post-hoc distribution can change that ranking or make the uncertainty more input-dependent.

### 5.8 Representative days

Days of minimum, median and maximum summed measured P (days 37, 345, 12), buses 39 (unmeasured, largest dev. RMSE), 29 (unmeasured, smallest dev. RMSE), 40 (measured, largest dev. RMSE). The mean is shared; T's bands (filled) are narrower than G's (lines) at 50 % and wider at 99 %. Buses 39 and 40 have almost identical voltage traces and errors.

![min load](figures/representative_day_min_load.png)

![median load](figures/representative_day_median_load.png)

![max load](figures/representative_day_max_load.png)

### 5.9 Runtime

Artifact verification 10.2 s (rebuilds inputs and re-runs the checkpoint), final fit 0.008 s, 15-fold CV 0.13 s, test evaluation including bootstrap 1.08 s; 4-vCPU cloud container, CPU only, float64.

## 6. Assessment against the pre-registered criteria

| condition (all 43 buses pooled) | T − G | T − G_c | met |
|---|---|---|---|
| NLPD lower, 95 % interval below 0 | -0.0424 [-0.0665, -0.0233] | -0.0455 [-0.0714, -0.0249] | yes |
| MACE lower, 95 % interval below 0 | +0.0021 [-0.0137, +0.0144] | +0.0030 [-0.0106, +0.0125] | no |
| CRPS (secondary) | +0.0008 [-0.0021, +0.0038] | +0.0011 [-0.0013, +0.0035] | no CRPS effect |

**"T genuinely improves over both G and G_c": not met.** Changing the shape improves the likelihood of the observations robustly and beyond what rescaling achieves (rescaling alone is slightly harmful). It does not improve interval calibration across levels or CRPS. The MACE intervals are wide (about ±0.014) because coverage varies strongly from day to day.

## 7. Discussion

**What T fixes.** On the calibration days G's error is a shape error: its standardized errors have the right size (RMS z 0.983) but heavy tails (excess kurtosis 2.51), so G is too wide in the core and too narrow in the tails. T, with ν ≈ 7.3, fits this shape. Held out on calibration days its coverage is close to nominal at every level. On the test days it still predicts the tails much better and gives better NLPD on every bus.

**Why coverage does not improve on the test days.** The test errors are about 10 % larger relative to σ (RMS z 1.076 vs 0.983), and this pushes every coverage down. For G this shift partly cancels its shape error at the central levels: its over-coverage at 50 % shrinks from 4.9 to 2.8 points. T has no shape error to cancel, so the shift appears in full as under-coverage at all levels. MACE averages absolute coverage errors over five levels and rewards this cancellation; NLPD, PIT and the tail exceedances, which look at the whole distribution, favour T. Neither model is calibrated on the test days: G has the wrong shape, T the wrong scale.

**Where the scale shift comes from (post hoc, descriptive).** The median daily RMS z is similar on the two day sets (0.949 calibration, 0.986 test). The difference comes from a group of difficult test days with daily RMS z up to 1.73 (the calibration maximum is 1.27); they are exactly the 9 days with the lowest daily 99 % coverage of G. Drawing 15 of the 61 test days at random gives a pooled RMS z between 0.968 and 1.187 (95 %); the calibration value 0.983 lies at the 5th percentile. So 15 calibration days determine a global scale only to roughly ±10 %. The leave-one-day-out CV could not reveal this, because it only resamples the calibration days, and none of them is as difficult as the 9 test days with daily RMS z above 1.27 (3, 27, 28, 52, 53, 55, 336, 345, 346).

**What remains.** The test tails are heavier than ν = 7.3 (observed/predicted exceedance 1.8 at |z| > 3, 3.5 at |z| > 5) and negatively skewed, which a symmetric distribution cannot represent. The large errors cluster on particular days, and σ ranks errors only weakly (Spearman ≈ 0.05). Both are input- and time-dependent problems. A shared post-hoc distribution changes the marginal shape of the predictive distribution; it cannot tell difficult timesteps from easy ones.

**Practical reading.** If the uncertainty is used through the likelihood (for example as weights or for bad-data detection), T is the better predictive distribution: about 0.04 nats per prediction, consistent across buses and days, and much more realistic tail probabilities. If it is used through central intervals at fixed levels, T is not better than G on these test days. The post-hoc step costs nothing to apply and leaves the GPR, its mean and its error ranking untouched.

## 8. Limitations and deviations

- **Exploratory.** The test days were examined before, including Model B's coverage pattern, which motivated the experiment. Before the protocol, an exploratory fit of a Student-t on the same 15 calibration days (ν ≈ 7.3, scale ≈ 0.83, ≈ 0.02 nats with a 2-fold day split) was also run; the protocol discloses it. The results are therefore not a confirmatory test.
- **No method deviation.** Parameters, levels, metrics and criteria are those of the protocol; nothing was changed after the test results were seen.
- **Order of work.** The test metrics were computed first (presentation disabled). The figure and report code was written afterwards, with the test numbers known; it reads only the exported files. Two figure legends were moved after inspection because they overlapped data.
- **Post-hoc additions** (descriptive, outside the protocol, no effect on any parameter or criterion): the NLPD decomposition by |z|, the moments of z by day set, the daily RMS z and the 15-day resampling (`metrics/posthoc_*`).
- **Scope.** One season, one network, one GPR (Model B), one split; 15 calibration days. Day-block bootstrap intervals treat days as exchangeable and ignore the dependence between neighbouring days.
- **References cited from knowledge** (not re-checked online in this session): Gneiting & Raftery 2007; Gneiting, Balabdaoui & Raftery 2007; Lange, Little & Taylor 1989; Kuleshov, Fenner & Ermon 2018.

## 9. Reproduction and files

```bash
PYTHONPATH=src python scripts/run_student_t_experiment.py --stage calibration
PYTHONPATH=src python scripts/run_student_t_experiment.py --stage test
PYTHONPATH=src python scripts/run_student_t_experiment.py --stage report
```

- Code: `src/gpr_calibration/student_t/` (`artifacts.py` import and checks, `distributions.py` densities, CRPS and fitting, `evaluation.py` metrics and bootstrap, `pipeline.py` stages, `figures.py`, `report.py`); tests: `tests/test_student_t.py`.
- `PROTOCOL.md` (parent directory), `frozen_parameters.json` (parameters, fit diagnostics, CV summary, hashes), `manifest.json`.
- `inputs/`: verified checkpoint copy, extracted Model B arrays, provenance and source records.
- `metrics/`: `calibration_*` (calibration stage), `test_*` (pre-registered test metrics), `posthoc_*` (descriptive additions).
- `validation/`: artifact checks, test checks, consistency with the source Model B metrics.
- `figures/`: reliability, PIT, tails, per-bus, daily, representative days, calibration stage.

## References

- Andrews, D. F. & Mallows, C. L. (1974). Scale mixtures of normal distributions. *JRSS B*, 36(1), 99–102.
- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
- Gneiting, T., Balabdaoui, F. & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *JRSS B*, 69(2), 243–268.
- Jordan, A., Krüger, F. & Lerch, S. (2019). Evaluating probabilistic forecasts with scoringRules. *Journal of Statistical Software*, 90(12). doi:10.18637/jss.v090.i12
- Jylänki, P., Vanhatalo, J. & Vehtari, A. (2011). Robust Gaussian process regression with a Student-t likelihood. *JMLR*, 12, 3227–3257.
- Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. *ICML*, PMLR 80.
- Lange, K. L., Little, R. J. A. & Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution. *JASA*, 84(408), 881–896.
- Levi, D., Gispan, L., Giladi, N. & Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in regression tasks. *Sensors*, 22(15), 5540.
- Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Vanhatalo, J., Jylänki, P. & Vehtari, A. (2009). Gaussian process regression with Student-t likelihood. *NeurIPS* 22.
