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
