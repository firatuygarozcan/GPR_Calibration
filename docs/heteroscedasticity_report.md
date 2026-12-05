# Input-dependent heteroscedastic uncertainty for the winter |V| estimator

Scientific report of the experiment on branch `experiment/winter-heteroscedasticity` of GPR_Calibration
(winter, voltage magnitude only, 43 non-reference target buses). All numbers are produced by
`scripts/run_heteroscedastic_experiment.py` and stored in `results/heteroscedastic/winter/`. The generated
tables there (`REPORT.md`) are the authoritative source for every value quoted below. The interactive
dashboard is `results/heteroscedastic/winter/dashboard.html`.

Notation. For target bus *i* and input *x*: GP predictive mean μ_i(x), latent (epistemic) variance
v_lat,i(x), learned constant residual variance w_i, and input-dependent residual variance w_i(x).
Errors e = |V|_true − μ, standardized residual z = e/σ, σ² = v_lat + w. Variances are in p.u.² and standard
deviations in p.u. NLPD is in nats per prediction and lower is better; CRPS is in p.u. and lower is better.
Configurations:

| | GP mean and v_lat | residual variance | inputs |
|---|---|---|---|
| **A0** | original GP (pilot) | constant w_i (learned) | original 39 noisy inputs |
| **A** | ZI GP | constant w_i (learned) | zero-injection treated inputs |
| **B** | ZI GP (identical to A) | w_i(x) = w_i·exp(g(x)), selected on the 5 days | zero-injection treated inputs |
| **C** | ZI GP (identical to A) | constant, re-estimated by Gaussian ML on the 5 days (control) | zero-injection treated inputs |

None of the configurations uses the pilot's global or per-bus calibration, constant scaling factors,
cross-bus correlation, a joint covariance or Monte Carlo propagation. These implementations are untouched,
and a test asserts that the new package does not import them.

---

## 0. Summary

**Experimentally verified (61 independent test days, day-level paired statistics):**

1. B improves the proper scores over the homoscedastic baseline A:
   - NLPD −0.0228 per prediction, 95 % day-bootstrap interval [−0.0374, −0.0112]; B is better on 48 of 61 days.
   - CRPS −0.84·10⁻⁶ p.u. (−0.40 %), interval [−1.11, −0.58]·10⁻⁶; better on 48 of 61 days.
   - The effect is small in absolute terms but consistent: CRPS improves on all 43 buses and NLPD on 34 of 43.
2. The improvement comes from the input dependence, not from re-estimating the variance level. The
   constant control C, fitted on the same 5 days, is *worse* than A (NLPD +0.0037, CRPS +0.32·10⁻⁶). B beats
   C by 0.027 NLPD (better on 50 of 61 days).
3. B redistributes interval width instead of inflating it. The mean 95 % width rises by 0.6 % (not
   significant at day level), while the width now follows the operating point:
   - widths grow by +9.8 % in the highest-load tercile (95 % coverage 90.3 → 92.5 %, z RMS 1.27 → 1.15);
   - widths shrink by −9.2 % in the lowest-load tercile, where A over-covers (96.2 → 95.2 %, z RMS 0.91 → 0.99);
   - error–σ association within a bus rises from Spearman ρ 0.067 to 0.172, and ENCE falls from 0.087 to 0.069.
4. B fails where the 5 variance-model days contain almost no information. Under reverse power flow (89 test
   steps on 9 days, against 2 steps in the variance-model days), B narrows the intervals although errors are
   larger:
   - 95 % coverage 88.9 % (A) → 82.4 % (B); NLPD −6.107 → −5.887;
   - the single worst test day for B (day 39, 19 reverse-flow steps) is such a day;
   - B is also slightly worse in the high-PV stratum.
5. A level miscalibration common to A, B and C remains on the test days:
   - z RMS 1.087 (A) and 1.067 (B); 95 % coverage 93.6 % and 94.0 %;
   - test errors are 17 % larger in mean square than on the 5 variance-model days.
   B anchors its level to the GP's w_i by design and therefore does not correct this.
6. The zero-injection treatment alone (A vs A0) improves CRPS by 0.94·10⁻⁶ and NLPD by 0.0057. This CRPS gain
   is of the same size as the heteroscedastic one and comes mainly from the predictive mean (RMSE
   4.068 → 4.051·10⁻⁴ p.u.). It must not be attributed to heteroscedasticity. The A vs B comparison is free of
   it because A and B share the same GP.

**Selected model:** anchored multiplicative w_i(x) = w_i · exp(γ · z_vmean(x)). There is one shared slope on
the standardized mean measured voltage, the level is fixed at the GP's learned w_i, and the feature is
clipped to the range of the 5 days. Fitted slope γ = −0.229 per standard deviation (0.0023 p.u.) of the
feature, so a 0.001 p.u. lower mean measured voltage multiplies w_i by about 1.10. Multipliers on the test
days range from 0.61 to 2.10 (5–95 %: 0.73–1.47).

**Answer in one sentence:** an anchored, strongly pooled post-hoc heteroscedastic residual variance gives a
small, statistically clear and width-neutral improvement of probabilistic quality on independent days. Five
days are sufficient to learn the dominant load-related variance shape, but not the behaviour in rare
conditions (reverse power flow, high PV) or the overall level. Further investigation is justified, with more
representative variance-model data (section 14).

---

## 1. Original model and uncertainty formulation

Verified against the source (`models/per_output_noise.py`, `pipeline.fit_gp`, `dataset.py`):

- **Inputs.** Noisy measurements of P, Q and |V| at the 13 measured buses (30 % sensor ratio, seed 42).
  Relative noise is 1/3 % for P and Q and 1/6 % for |V| (3σ = 1 % and 0.5 %). The 39 input columns are
  standardized with scikit-learn's `StandardScaler`, fitted on the training rows.
- **Outputs.** |V| at the 43 non-reference buses, each standardized by its training mean and standard
  deviation s_i.
- **Kernel.** One shared kernel K_f = c·RBF(l) with an isotropic length scale. All outputs share c and l.
- **Noise.** One learned homoscedastic noise level w_i per output, K_i = K_f + (w_i + α)I with α = 10⁻¹⁰.
  Hyperparameters [log c, log l, log w_1 … log w_43] are optimized by L-BFGS-B on the summed log marginal
  likelihood, warm-started from the shared-noise fit. A single eigendecomposition of K_f serves all outputs.
- **Prediction** (normalized units):
  - mean_i = k_*ᵀK_i⁻¹y_i;
  - latent_i = c − k_*ᵀK_i⁻¹k_* (clamped at 0);
  - predictive_i = latent_i + w_i.
- **Physical units.** Variances are multiplied by s_i², so v_orig,i(x) = v_lat,i(x) + w_i in p.u.².

The residual variance dominates the predictive variance. On the test days the latent share
v_lat/(v_lat + w_i) has a time average of only 4–6 % per bus (`REPORT.md` §8). It rises to about 50 % in rare
evening-peak steps (figure `uncertainty_decomposition.png`). The homoscedastic σ is therefore almost constant
within a bus: the within-bus coefficient of variation of σ is 0.044 for A. This is the motivation for the
experiment.

## 2. Zero-injection buses

**Identification** (`heteroscedastic/zero_injection.py`). A bus is zero-injection (ZI) if:

- no in-service injecting element is connected (load, sgen, gen, storage, shunt, motor, asymmetric load/sgen,
  ward, xward, svc, ssc, vsc, ext_grid, dcline);
- it is not fused through a closed bus–bus switch with a bus that has such an element;
- it is not a reference bus;
- it is not isolated.

Power-flow values are never used for the classification, so an instantaneous zero cannot qualify a bus. Out-of-service elements are listed separately.

| pandapower index | SimBench name | measured | branch degree | justification |
|---|---|---|---|---|
| 2 | LV4.101 Bus 35 | yes | 3 | junction of 3 cables, no element connected |
| 15 | LV4.101 Bus 32 | yes | 4 | junction of 4 cables, no element connected |
| 18 | LV4.101 Bus 28 | no | 3 | junction of 3 cables, no element connected |
| 38 | LV4.101 Bus 39 | no | 3 | junction of 3 cables, no element connected |

**Verification** against the clean AC power flow over all 8736 time steps of the year:

- `res_bus` P and Q are exactly 0 at these buses;
- the injection recomputed from Ybus·V is below 6·10⁻⁹ MVA;
- the set of buses with identically zero P and Q equals the identified set;
- no other bus has a zero P and Q at any instant.

Result: `zero_injection/verification.json`, passed. The topology and the ground truth are not modified.

**Treatment** (identical for training, variance-model and test rows, and for A, B and C):

- The noisy P and Q columns of the two measured ZI buses (2 and 15) are removed. They were exact zeros plus
  measurement noise with standard deviation 10⁻⁶ (relative noise of a zero is floored in the measurement
  model). After standardization they were pure noise with unit variance and entered the isotropic RBF
  distance as random dimensions.
- Known-information columns P = 0 and Q = 0 are added for all four ZI buses: 8 columns, exactly zero, no noise.
- Voltage measurements and their noise are unchanged, and no measurement is added.

Inputs: 39 original → 43 columns = 35 noisy physical measurements + 8 known zeros
(`inputs/input_dimensionality.json`, `inputs/input_columns_zi.csv`).

**Normalization.** The fitted `StandardScaler` gives these columns mean 0, variance 0 and scale 1 (its
zero-variance rule), so they stay exactly 0 after scaling (`inputs/scaler_known_zero_columns.csv`). No
artificial noise is added. A constant column adds 0 to every squared distance of the isotropic RBF kernel,
so the effective kernel dimension is 35. In effect the treatment *removes the 4 pure-noise dimensions* and
records the physical knowledge explicitly. The known zeros carry no information about the operating point:
they are constant, and they are excluded from the variance-model features.

**Retraining.** The ZI GP was retrained on the 25 training days with the unchanged procedure. No checkpoint of
the original GP was reused. Hyperparameters: c = 11.61 (original 10.76); l = 37.13 (original 39.58); log
marginal likelihood 35 862 (original 35 537). The learned w_i changed by −1 % to +1.3 % (`REPORT.md` §4). The
original-input GP was also retrained as the historical reference A0. It reproduces the pilot's |V| GP:
max |Δμ| is 2.4·10⁻¹³ p.u. and the max relative Δσ is 1.0·10⁻¹⁰.

## 3. Literature review and considered approaches

- **Fully integrated heteroscedastic GPs.** Goldberg, Williams & Bishop (1998) place a second GP on log
  r(x), the input-dependent noise, which enters the training covariance K + diag(r(x_n)); inference by MCMC.
  Kersting et al. (2007, *most likely heteroscedastic GP*) replace this by an EM-like scheme: fit a
  homoscedastic GP, estimate empirical noise levels from its residuals, fit a second GP to the log noise, and
  iterate. Lázaro-Gredilla & Titsias (2011) give a variational treatment. All three change the training
  covariance, and therefore the posterior mean and the latent variance. They also need a second GP over the
  input space, which is hard to learn from 5 strongly autocorrelated days.
- **Variance regression (dispersion models).** Harvey (1976) models multiplicative heteroscedasticity,
  σ²(x) = exp(zᵀβ), estimated by maximum likelihood. Smyth (1989) extends GLMs with a separate log-linear
  dispersion submodel (*double GLM*). These are the statistical basis of the log-linear form and the Gaussian
  likelihood objective used here.
- **Post-processing of a fixed forecast.** EMOS / nonhomogeneous Gaussian regression (Gneiting et al. 2005)
  fits a predictive variance that depends on ensemble spread, on held-out data, by minimum CRPS or maximum
  likelihood, with the forecast model frozen. This is the closest analogue to the requested two-stage
  design: a frozen predictor and a variance model learned from a short training window. The proper-scoring
  framework (Gneiting, Balabdaoui & Raftery 2007, *maximize sharpness subject to calibration*) motivates NLPD
  and CRPS as the selection and evaluation criteria and the separate look at coverage and width.
- **Neural mean–variance networks.** Nix & Weigend (1994) learn mean and variance jointly by Gaussian NLL.
  Seitzer et al. (2022) show that NLL training can over-emphasize low-variance regions. Both are not
  appropriate for 5 days of data. Seitzer et al. also motivate keeping the mean fixed, as here.
- **Evaluation of conditional uncertainty.** Levi et al. (2022): binned RMSE vs root-mean variance (RMV)
  and the expected normalized calibration error (ENCE), which evaluate whether σ tracks the conditional error
  magnitude. These are used in `metrics/error_vs_uncertainty_*.csv`.
- **Temporal dependence.** Roberts et al. (2017): blocked cross-validation for dependent data. The day is the
  block here.
- **Zero injections in state estimation.** These are classically exact constraints, not noisy
  pseudo-measurements (equality-constrained WLS state estimation; Korres 2002; Abur & Expósito 2004). This
  supports treating P = Q = 0 as known, noiseless information.

**Choice.** A regularized log-linear residual-variance regression (Harvey/Smyth form), fitted by the Gaussian
likelihood *including* v_lat and post-processing the frozen GP (EMOS-style). Pooling is across buses, and
the level is either free (direct) or anchored to the GP's w_i. The candidate complexity is limited to a few
interpretable features. A second GP or a neural network is not justified with 5 days (section 12). The
fully integrated heteroscedastic GP is a different model; the difference is set out in section 5.

## 4. Direct vs anchored residual-variance modelling

Both are members of one family:

w_i(x) = w_i · exp(c_i + z(x)ᵀ(γ + δ_i)),

with the intercept penalty λ_int·mean_i(c_i²):

- **Direct (approach A of the specification)**, λ_int = 0. c_i is free, so the level is re-estimated from the
  5 days and w_i only fixes units. This is exactly exp(β_i,0 + β_iᵀz).
- **Anchored (approach B)**, λ_int > 0. The multiplier is shrunk towards 1 at the centre of the features.
  λ_int = ∞ fixes c_i = 0, so the geometric-mean level stays w_i and only the input-dependent shape is
  learned. The features are centred on the variance-model days.

**Evidence, all on the 5 days, LODO cross-validated** (`selection/stage_a_cv.csv`, `stage_b_cv.csv`):

- **Level only (Stage A).** CV NLPD improves monotonically with stronger anchoring. The fixed level
  (λ_int = ∞) is best. The direct refit is worse by 0.0089 (SE 0.0048, 1.9 SE), and C is the direct refit.
  The 5 days do *not* support re-estimating the level per bus. The per-bus direct estimates scatter from
  0.75 to 1.45 × w_i, which is mostly sampling noise of 5 autocorrelated days.
- **With input dependence (Stage B).** The best anchored specification (CV NLPD −6.5919) beats the best
  direct one (−6.5856).

**Test confirmation, frozen sensitivity variants** (never used for selection):

| variant | test NLPD | 95 % coverage |
|---|---|---|
| B with a direct intercept (S1) | −6.4996 | 93.60 % |
| B | −6.5058 | 94.04 % |
| C, direct constant | −6.4792 (worse than A's −6.4830) | — |

**Conclusion.** The anchored multiplicative formulation is more appropriate here. The GP's w_i is estimated
jointly with the kernel from 25 days (2400 steps × 43 buses). That is a better level estimate than any
5-day refit. The 5 days carry usable information on *relative* changes (the shape), not on the level.

## 5. Selected variance model and mathematical formulation

Frozen specification (`selection/frozen_specification.json`, hash `49b85d7e643088e6`): `shared |
features = v_mean | λ_int = ∞ | λ_shared = 0.1`. That is

w_i(x) = w_i · exp(γ · z(x)),
z(x) = (clip(v̄_meas(x), [v_lo, v_hi]) − m) / s,
σ²_B,i(x) = v_lat,i(x) + w_i(x).

- v̄_meas is the mean of the 13 noisy measured voltages at the time step.
- m = 1.01969 and s = 0.002304 p.u. are fitted on the 5 days. Inside each CV fold they are fitted on the
  4 training days.
- [v_lo, v_hi] = [1.01221, 1.02469] p.u. is the range on the 5 days.
- γ = −0.2287, with one parameter shared by all buses.

**Fitting.** Penalized Gaussian negative log-likelihood of the errors on all 480 × 43 rows of the 5 days:

L(θ) = mean_t,i ½[log(v_lat,ti + w_i e^{η_ti}) + e_ti² / (v_lat,ti + w_i e^{η_ti})] + λ_int·mean(c²) + λ_shared·|γ|² + λ_dev·mean(|δ_i|²).

- **Latent variance.** v_lat enters every term. Squared errors are never used as variance targets and v_lat
  is never subtracted from them (`test_objective_is_the_gaussian_nll_including_the_latent_variance`).
- **Optimization.** L-BFGS-B with an analytic gradient, checked against finite differences in the tests.
- **Positivity** holds by construction (exp). Clipping keeps it bounded under extrapolation, and |c_i| is
  bounded by log 10⁶ as a numerical guard. The guard is never active (`intercepts_at_bound` = 0).
- **No double counting.** At prediction w_i(x) *replaces* w_i; it is not added. The exported predictions
  contain w_A = w_i and w_B = w_i(x) separately, and the tests reproduce the pooled NLPD from
  σ² = v_lat + w_B.

**Difference from a fully integrated heteroscedastic GP.**

- Here the GP is trained once with constant w_i and stays frozen. μ(x) and v_lat(x) are identical in A, B
  and C, and only the predictive noise term changes.
- In an integrated heteroscedastic GP, r(x_n) enters K + diag(r) during training. Noisy training points
  would be down-weighted, which changes the mean, v_lat and the kernel hyperparameters.
- The post-hoc w_i(x) is therefore a model of the *predictive error variance of a fixed predictor* on new
  days. It absorbs observation noise, unresolved model error and any conditional bias of the frozen mean,
  and is **not** an estimate of physical measurement noise or pure aleatoric uncertainty.
- The latent variance is still computed under the homoscedastic training assumption.

## 6. Features

Inference-time features per time step, computed from the noisy physical measurement columns only
(`variance_model.operating_features`):

| feature | definition | physical rationale |
|---|---|---|
| p_sum | Σ measured P | loading level |
| q_sum | Σ measured Q | reactive loading |
| v_mean | mean measured |V| | system loading / voltage level, low under heavy load and high under PV export |
| v_spread | max − min measured |V| | voltage dispersion along the feeders |
| p_min | min measured P | local export / reverse-flow indicator |
| log v_lat | log latent variance of the bus | input-space novelty (model-derived) |

- No ground-truth load, PV or unmeasured voltages are used.
- The constant known zero-injection inputs are excluded because they carry no operating-point information.
- Time-only features are shared by all buses.

**Candidates evaluated.** 10 feature sets: each single feature, {p_sum, q_sum}, {p_sum, v_mean, v_spread},
all five measurement features, {log v_lat} and {p_sum, log v_lat}. The sets were kept deliberately small for
5 days of data.

**Result.** v_mean alone is best by CV. log v_lat is the worst feature, no better than the constant model:
the latent variance carries no information about the size of the residual errors. Multi-feature sets are
not better than v_mean alone (`REPORT.md` §5).

**Interpretation (hypothesis).** v_mean summarizes the loading of the network. Low measured voltages
coincide with high load, where the unmeasured buses' voltages depend more on the individual (unobserved)
loads, so the GP's mapping errors grow. This is a plausible physical explanation, not a verified causal
mechanism.

v_mean has a known ambiguity: high v_mean occurs both at light load (small errors) and during PV export (not
small errors). The 5 days cannot resolve this ambiguity (sections 10 and 12).

## 7. Training and validation methodology

**Data.** The frozen ZI GP predicts all 96 steps of the 5 variance-model days (7, 26, 44, 338, 357), giving
480 × 43 rows. Each row has noisy inputs, ZI information, truth, mean, signed and squared error, v_lat, w_i
and the total variance. Alignment and units are checked in code: physical variance = normalized variance
× s_i², and the ZI-GP retraining check matches the pilot.

**Protocol.** Pre-declared in `selection.py`, with every step on the 5 days only:

1. **Unit of resampling.** Leave-one-day-out CV (5 folds) for every candidate. Feature standardization and
   clipping ranges are fitted inside the fold. A random time-step split would leak through the strong
   autocorrelation (Roberts et al. 2017). About 68 % of the squared error is a component common to all buses
   at a time step (`representativeness/error_structure.json`).
2. **Stage A, level.** Constant models over λ_int ∈ {0, 10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, ∞}. The rule picks the
   most anchored λ_int within one SE of the best; result: ∞.
3. **Stage B, input dependence.** 220 specifications: 10 feature sets × structure (shared, partial,
   independent) × slope penalties × intercept treatment (direct, Stage-A choice). The rule takes the best by
   mean CV NLPD, then the *simplest* specification within one SE of it. The order of simplicity is: shared <
   partial < independent, then fewer features, stronger penalty, stronger anchoring. The CV-best
   specification (independent slopes) is reported as sensitivity variant S2.
4. **Control C.** The constant model with the matched intercept treatment equals A when λ_int = ∞, so the
   re-estimation control is the direct constant ML fit on the 5 days. This is what the specification asks
   for: a constant-only residual variance regression fitted on the same days.
5. **Verdict rule.** Heteroscedasticity counts as supported by the variance-model data if B beats the matched
   constant model by more than one SE of the paired day-wise CV NLPD differences. Observed: −0.0142 ± 0.0101
   (1.41 SE), B better on 4 of 5 days, so supported, but narrowly. CRPS: −6.1·10⁻⁷ ± 3.1·10⁻⁷ (2.0 SE).
6. **Freezing.** The selected specifications (B, C, S1, S2) are written to `frozen_specification.json` before
   any test day is scored. The test stage reads them back from that file. The models are then refitted on
   all 5 days.

**Transparency note.** An exploratory script run during development, before the selection grid was coded,
printed the mean z² of configuration A on the *test* days by quintile of the candidate features. The
candidate feature list was defined before that output. The selection itself runs exclusively on the 5 days
and chose v_mean by its own criterion. Still, the grid was coded after that output was seen, so a subtle
influence on the design of the candidate set cannot be excluded with certainty. No specification, penalty or
rule was changed after the test evaluation.

**Correction (added later).** The note above is incomplete. Besides the quintile table, the script printed
the test-day feature distributions, out-of-range fractions, the time-of-day z² pattern, the daily z² range
and the error-structure shares. The selected penalty (λ_shared = 0.1) was also an artefact of the grid's
upper bound. The full account, robustness checks on the five days and their consequences are in
`docs/heteroscedasticity_protocol_deviation.md`. The corrected four-season experiment is described in
`docs/seasonal_heteroscedasticity_protocol.md`, and its results in
`docs/seasonal_heteroscedasticity_report.md`. The results of this report are unchanged and remain those of
the original protocol.

## 8. Implementation changes

All new code is in the separate package `src/gpr_calibration/heteroscedastic/`. No existing module, result
or test was modified.

| file | content |
|---|---|
| `zero_injection.py` | ZI identification, power-flow verification, ZI input treatment, scaler checks |
| `gp_stage.py` | data, both GPs (original / ZI inputs) via the unchanged `pipeline.fit_gp`, decomposed predictions in physical units |
| `variance_model.py` | features, transforms, `VarianceSpec`, `ResidualVarianceModel` (objective, gradient, fit, predict), LODO CV |
| `selection.py` | the pre-declared protocol, fold coefficients, learning curve, conditional-bias check |
| `evaluation.py` | scopes, metrics, paired day tests, conditional / reliability / PIT / error-vs-σ tables, residual-variance tables |
| `pipeline.py` | end-to-end run, frozen-spec hand-off, post-hoc diagnostic, exports, manifest |
| `figures.py`, `dashboard.py`, `report.py` | 14 PNG figures, self-contained HTML dashboard, generated `REPORT.md` |
| `scripts/run_heteroscedastic_experiment.py` | command line entry point |
| `tests/test_heteroscedastic.py` | 21 tests (section 16) |

Results are in `results/heteroscedastic/winter/`. Caches and checkpoints are in the git-ignored
`outputs/heteroscedastic/`.

## 9. Controlled experimental results

All values are pooled over the 61 test days × 96 steps × 43 buses (251 808 predictions).
Δ values are day-level means with 95 % day-bootstrap intervals.

| configuration | MAE (10⁻⁴) | RMSE (10⁻⁴) | NLPD | CRPS (10⁻⁶) | cov 50 | cov 90 | cov 95 | width 95 (10⁻³) | z RMS |
|---|---|---|---|---|---|---|---|---|---|
| A0 original inputs | 2.900 | 4.068 | −6.4772 | 209.79 | 52.0 | 89.2 | 93.52 | 1.3913 | 1.092 |
| A homoscedastic | 2.887 | 4.051 | −6.4830 | 208.85 | 52.2 | 89.3 | 93.58 | 1.3893 | 1.087 |
| **B heteroscedastic** | 2.887 | 4.051 | **−6.5058** | **208.01** | 51.9 | 89.9 | 94.04 | 1.3976 | 1.067 |
| C constant refit | 2.887 | 4.051 | −6.4792 | 209.16 | 52.1 | 89.0 | 93.38 | 1.3952 | 1.094 |

**Paired comparisons:**

| | NLPD Δ [95 % CI], days better | CRPS Δ (10⁻⁶) [95 % CI], days better | width 95 Δ (10⁻⁶) | cov 95 Δ |
|---|---|---|---|---|
| B − A | −0.0228 [−0.0374, −0.0112], 48/61 | −0.84 [−1.11, −0.58], 48/61 | +8.3 [−5.9, 21.6], n.s. | +0.46 pp |
| C − A | +0.0037 [0.0016, 0.0061], 17/61 | +0.32 [0.27, 0.36], 2/61 | +5.9 | −0.20 pp |
| B − C | −0.0266 [−0.0407, −0.0159], 50/61 | −1.16 [−1.42, −0.90], 51/61 | +2.4, n.s. | +0.66 pp |
| A − A0 (ZI effect) | −0.0057 [−0.0081, −0.0034], 45/61 | −0.94 [−1.36, −0.50], 47/61 | −2.0 | +0.06 pp, n.s. |

- **Identical means and latent variances.** A, B and C have identical MAE, RMSE and bias, as they must. They
  share the same μ and v_lat arrays, which is asserted in the pipeline and tested on the exports.
- **Scopes** (`REPORT.md` §7): the B − A improvement holds in every scope. NLPD:
  - measured −0.0179 [−0.031, −0.007];
  - unmeasured −0.0250 [−0.040, −0.014];
  - zero-injection buses −0.0175 [−0.031, −0.006].
  It is largest for unmeasured buses.
- **Three effects kept apart:**
  - the input change (ZI treatment), A0 → A: affects the mean, v_lat and w_i;
  - re-estimating the residual level on new data, A → C: no gain, a small loss;
  - input-dependent heteroscedasticity, A → B and C → B: the main probabilistic gain.

  On NLPD the heteroscedastic gain is 4× the ZI gain; on CRPS they are comparable.
- **Day-wise consistency.** B is better on 48 of 61 days. The days on which A is better are dominated by
  high-PV and reverse-flow days: day 39 (19 reverse-flow steps, +0.095), day 36 (13 steps, +0.025) and
  day 31 (5 steps). Across days ΔNLPD correlates with the number of reverse-flow steps (r = 0.26) and
  negatively with load (r = −0.24).
- **Bus-wise consistency.** CRPS improves on 43 of 43 buses and NLPD on 34 of 43. 95 % coverage moves closer
  to nominal on 43 of 43. The 9 buses with worse NLPD are exactly the feeder branch SimBench Bus 36–44
  (pandapower 35–43, ΔNLPD up to +0.014). These buses have the largest residual variances (w_i up to
  33.6·10⁻⁸ p.u.²), and the single shared slope evidently fits that branch less well than the rest. The
  CV-best independent-slope variant S2 has a test NLPD of −6.5102; it was not selected, by the pre-declared
  one-SE rule.

## 10. Effect of heteroscedasticity on predictive uncertainty

Conditional results on the test days, all buses (`metrics/conditional_metrics.csv`; strata from the
ground-truth power flow, used only for evaluation; load and voltage terciles defined on the test days):

| stratum (steps / days) | cov95 A → B | z RMS A → B | NLPD A → B | width95 A → B (10⁻³) |
|---|---|---|---|---|
| load high (1952 / 60) | 90.3 → **92.5** | 1.269 → **1.151** | −6.252 → **−6.308** | 1.413 → 1.551 |
| load medium (1952 / 61) | 94.2 → 94.4 | 1.054 → 1.054 | −6.522 → −6.514 | 1.385 → 1.398 |
| load low (1952 / 61) | 96.2 → **95.2** | 0.909 → **0.990** | −6.675 → **−6.696** | 1.370 → 1.244 |
| min |V| low (1952 / 60) | 91.5 → 94.2 | 1.220 → 1.080 | −6.318 → −6.369 | 1.406 → 1.574 |
| night 00–06 (1464 / 61) | 95.8 → 94.7 | 0.936 → 1.022 | −6.650 → −6.671 | 1.369 → 1.234 |
| PV high (642 / 33) | 93.0 → 91.4 | 1.101 → 1.182 | −6.450 → **−6.413** (worse) | 1.416 → 1.343 |
| reverse flow (89 / 9) | 88.9 → **82.4** | 1.353 → **1.622** | −6.107 → **−5.887** (worse) | 1.463 → 1.225 |

**Verified:**

- **Wider intervals where errors are larger, narrower where they are smaller.** This holds for the
  load-driven variation, which covers more than 98 % of the test steps. In the high-load and low-voltage
  strata A is overconfident and B moves z RMS towards 1. In the low-load and night strata A is
  underconfident (over-covers) and B narrows the intervals; z RMS moves towards 1 and NLPD improves.
- **Uncertainty varies meaningfully within and across days:**
  - the within-bus coefficient of variation of σ rises from 0.044 to 0.125;
  - the median within-bus Spearman correlation of |e| and σ rises from 0.067 to 0.172, and within a day from
    0.074 to 0.154;
  - the across-day correlation of daily RMSE and RMV rises from 0.19 to 0.26;
  - ENCE falls from 0.087 to 0.069, while C has 0.096 (`metrics/error_vs_uncertainty_summary.csv`).
  - Figures: `errors_vs_uncertainty.png` and `temporal_heatmaps.png` (σ_B/σ_A follows the daily load
    profile: < 1 at night, > 1 in the morning and evening peaks).
- **The tails improve.** |z| > 3 falls from 1.49 % to 1.40 % and the excess kurtosis of z from 3.84 to 2.85.
  The tails remain far heavier than Gaussian (0.27 %).

**Not achieved:**

- **Generalization to unseen conditions.** With PV export the mean measured voltage is high, so B predicts a
  *small* residual variance (multiplier near its lower clip value 0.61). The errors under reverse power flow
  are, however, *larger* than average (A's z RMS 1.35), so B becomes markedly overconfident there. The 5
  variance-model days contain 2 reverse-flow steps, against 89 on the test days, so the CV could not detect
  this. p_min, the export indicator, was a candidate but cannot be learned from 2 steps. This is a direct
  consequence of the limited and unrepresentative variance-model data, not of the model class.
- **Level calibration.** Over all test steps B is still too narrow (z RMS 1.067, 95 % coverage 94.0 %). The
  test days have larger errors than both the GP training and the variance-model days. The MSE ratio of test
  to variance-model days is 1.167. Day-to-day error-level variation (daily mean error per bus: 9 % of the
  MSE) is not predictable from the features. Correcting the level is the job of the calibration layer, which
  is deliberately excluded here.

## 11. Magnitude and stability of the residual variances

- **Per-bus magnitudes** (`residual_variance/residual_variance_by_bus.csv`, `REPORT.md` §8; dashboard
  per-bus view with *residual variance*):
  - The GP's w_i ranges from 3.8 to 33.6·10⁻⁸ p.u.² (√w_i = 0.20–0.58·10⁻³ p.u.).
  - B's w_i(x) ranges per bus from 0.61 w_i to 2.10 w_i. The test-step quantiles q05, median and q95 are
    0.73, 0.99 and 1.47 × w_i, identical for all buses because the multiplier is shared.
  - The geometric mean multiplier on the test days is 1.002 (exactly 1 on the variance-model days by
    construction), so B does not shift the level.
  - The latent share drops slightly, from 5.4 % to 5.2 % on average.
- **The new residual variance is neither systematically larger nor smaller.** The multiplier distribution is
  centred at 1, and deviations of −40 % to +110 % occur only at the extremes of the load range. These are
  supported:
  - the fitted slope is stable across the 5 CV folds (`variance_model/fold_coefficients_B.csv`);
  - the learning curve improves monotonically with the number of fit days (`REPORT.md` §5);
  - the test strata confirm both directions of the change (section 10).
  Clipping prevents extrapolation beyond the 5-day range, but 0.9 % of the test steps lie outside it. The
  unclipped variant S3 is marginally worse (−6.5047 vs −6.5058).
- **The constant control C is unstable.** Its per-bus multipliers spread from 0.75 to 1.45, which reflects
  the noise of re-estimating 43 levels from 5 days. That instability explains why C is worse than A on the
  test days although it has the "freshest" data.
- **Flexible variants are less stable.** The CV-best independent-slope variant S2 reaches multipliers up to
  5.8 on single buses (`residual_variance/multiplier_distribution.csv`). That is the type of instability the
  one-SE rule is meant to avoid. Its small test advantage over B (−6.5102 vs −6.5058) is within the
  day-level uncertainty and is not a reason for retrospective re-selection.

## 12. Limitations of the five-day variance-model dataset

- **Effective sample size.** Within a day the 96 × 43 residuals are strongly dependent (68 % common-mode
  share across buses, smooth in time). The effective information is closer to 5 independent days than to
  20 640 points. Every selection statistic therefore has only 5 paired day differences, and the CV verdict
  for heteroscedasticity (1.41 SE) is narrow.
- **Representativeness** (`representativeness/feature_ranges.csv`, `REPORT.md` §9):
  - Load, measured mean voltage and voltage spread of the 5 days cover 98–99 % of the test steps; 10–20 test
    days have at least one step outside the range.
  - The 5 days contain 2 reverse-flow steps and a maximum PV of 46.7 kW. The test days contain 89
    reverse-flow steps on 9 days and up to 64.1 kW.
  - Minimum true |V|: 1.0073 p.u. (5 days) vs 1.0031 p.u. (test).
  - The days are not representative of PV export conditions, and B fails exactly there.
- **Error level.** The variance-model days have a 14 % smaller mean squared error than the test days. A
  level learned from them (C) is biased low, which is one reason why anchoring to the GP's w_i is better.
- **Learning curve** (LODO over all subsets, `variance_model/learning_curve.csv`):
  - B's held-out NLPD improves from −6.5851 (1 fit day) to −6.5894 (4 fit days). With a single day it
    already beats the fixed level (−6.5752).
  - The direct constant C stays worse than the fixed level even with 4 days (−6.5663).
  - So the shape is learnable from very few days; the level is not.
- **Post-hoc data-sufficiency diagnostic** (`post_hoc/`, leave-one-test-day-out on the 61 test days, never
  used for choices):
  - Refitting B's model class on 60 test days does not improve on the 5-day B (NLPD −6.5031 vs −6.5058).
    The load-related shape is already captured, and more data of the same kind does not refine it.
  - The constant class with 60 days reaches nominal coverage (95.0 %), but its NLPD (−6.4874) remains far
    below B. Against A, the gain is −0.0045 per day (SE 0.0052, better on 24 of 61 days), i.e. not
    distinguishable from zero.
  - B's shape with a per-bus level re-estimated from 60 days (S1 class) gives nominal coverage (95.0 %,
    z RMS 0.98, 95 % width 1.488·10⁻³ p.u.) at NLPD −6.5047:
    - vs the 60-day constant: −0.0172 per day (SE 0.0051, better on 50 of 61 days). The shape gain
      survives a well-estimated level correction, so it is not an artefact of A's level miscalibration;
    - vs the frozen 5-day B: +0.0011 per day (SE 0.0034, better on 21 of 61 days). The level correction
      moves coverage and z RMS to nominal but adds no NLPD.
    So level and shape are compatible, and practically all of the NLPD gain comes from the shape. The
    level fixes coverage, which matters for interval reporting rather than for the proper scores.
  - What more data *would* add is coverage of rare conditions (reverse flow, high PV), which requires
    representative days rather than more days.

## 13. Methodological weaknesses and unresolved questions

1. **The learned w_i(x) is a predictive error variance, not noise.** The mean is frozen, so w_i(x) also
   absorbs conditional bias and model error. A linear conditional-mean correction on the same features does
   *not* generalize across the 5 days: it worsens the held-out MSE on 4 of 5 days
   (`variance_model/conditional_bias_variance_model_days.csv`). On the test days such a correction would
   explain only 1.1 % of the MSE, in-sample and post hoc. Systematic conditional bias as a function of these
   features is therefore small. Day-level bias (9 % of the MSE) is not explained by the features.
2. **Gaussian assumption.** z has heavy tails (excess kurtosis 2.8–3.8). NLPD rewards variance changes in the
   tails, and CRPS is less sensitive. Both agree on the sign of every main comparison.
3. **Shared multiplier.** One slope for all buses fits a common-mode error structure. It is less good on the
   branch Bus 36–44, which is the high-variance end of the network. Partial pooling was a candidate and was
   within one SE, but was not selected by the simplicity rule.
4. **Narrow CV evidence.** The internal verdict rests on 5 day-differences (1.41 SE). The test evidence is
   much stronger (61 days), but the selection would have been fragile with a different 5-day split.
5. **Post-hoc, not integrated.** v_lat and μ are computed under homoscedastic training noise. Whether an
   integrated heteroscedastic GP would change the mean appreciably is unresolved. Given the dominance of w_i,
   it would change the weighting of training days by their noise level.
6. **Transparency note on the exploration** (section 7).
7. **Single season, single network, |V| only**, as specified.

## 14. Recommendations

1. **Representative variance-model data before more complexity.**
   - Cross-fitted (out-of-fold) GP residuals on the 30 original training days would give 6× more
     variance-model data without touching the test days. The cost is refitting the GP K times.
   - Stratify the held-out days to include PV-export and reverse-flow conditions.
2. **Features that separate light load from PV export.** Candidates are p_min or a measured-export indicator
   with enough support in the data, possibly interacting with v_mean. Time of day is available at inference
   and is physically motivated for PV. Adding it must go through the same protocol.
3. **Combine with level calibration in the planned follow-up.** The anchored model leaves the level to w_i,
   which is miscalibrated on the test days (z RMS 1.07). Heteroscedastic shape plus calibrated level
   addresses different errors. In the post-hoc diagnostic (section 12), the shape gain persists after a
   60-day level correction, and the level correction brings coverage to nominal without an NLPD gain. The
   expected benefit of the combination is therefore calibrated intervals, not a better proper score.
4. **Cross-bus structure.** About two thirds of the error is common to all buses at a time step. A shared
   heteroscedastic multiplier is the marginal view of a time-varying common factor, so a heteroscedastic
   common-factor covariance is the natural joint extension in the correlation experiment.
5. **Heavier-tailed predictive distributions** (e.g. Student-t with a learned degree of freedom) are worth
   testing with proper scores.
6. **An integrated heteroscedastic GP** (Kersting et al. 2007; Lázaro-Gredilla & Titsias 2011) only after
   the post-hoc model shows benefit with representative data. The expected gain is in the mean weighting,
   not in the variance shape already captured here.

## 15. Answers to the research questions

**Does heteroscedasticity improve probabilistic prediction quality?**
Yes, modestly and significantly (verified). NLPD −0.023 and CRPS −0.40 % against A, both with day-bootstrap
intervals excluding 0. B is better on 48 of 61 days and improves CRPS on 43 of 43 buses.

**Does predictive uncertainty respond more meaningfully to operating conditions?**
Yes, for load-driven conditions (verified):
- wider intervals in high load and low voltage, where A is overconfident;
- narrower intervals at night and light load, where A is underconfident;
- error–σ rank correlation ×2.6, ENCE −20 %.
No for PV export and reverse flow, where B becomes more overconfident than A (verified, a negative result).

**Does the input-dependent model provide benefits beyond a simple constant residual variance adjustment?**
Yes (verified). The constant refit C on the same 5 days is worse than A, and B beats C by 0.027 NLPD on
50 of 61 days.

**Direct or anchored formulation?**
Anchored, supported by both CV and the test sensitivity variants. Fixing the level at the GP's w_i and
learning only a pooled shape is more robust than re-estimating the level from 5 days.

**Does the new residual variance remain statistically meaningful relative to the original w_i?**
Yes. The multiplier is centred at 1 (geometric mean 1.00), varies within 0.61–2.10 with a stable fitted
slope, and the direction of every change is confirmed by the stratified test results. It should be read as
a predictive error variance, not as measurement noise.

**Are the improvements consistent across buses and test days?**
Largely:
- 48 of 61 days and 34 of 43 buses for NLPD; 43 of 43 buses for CRPS and coverage.
- Exceptions are systematic, not random: reverse-flow and high-PV days, and the branch Bus 36–44.

**Are improvements achieved without unnecessarily increasing interval widths?**
Yes (verified). The mean 95 % width changes by +0.6 % (not significant). Width is moved from low-error to
high-error conditions.

**Does the model generalize beyond the five held-out days?**
For the conditions represented in them, yes. 61 independent days show the predicted gains, and a refit on
60 test days (post hoc) is no better. It does not generalize to conditions the 5 days do not contain
(reverse flow and high PV).

**Are five days sufficient?**
For a single pooled load-related shape, yes (verified by the learning curve and the post-hoc refit). For the
level, for bus-specific shapes and for rare conditions, no (verified for the level; very likely for the
rare conditions). Even 60 days of level data bring coverage to nominal but leave NLPD unchanged
(section 12), so the 5-day limitation costs interval calibration rather than probabilistic accuracy.

**Is the additional model complexity justified?**
The selected model adds *one* parameter (a shared slope) and a clipping range. This is justified by a
significant test improvement at no width cost. More complex variants (independent slopes, several features)
are not justified by the 5-day data.

**Is the approach suitable for a master's thesis on learning-based probabilistic DSSE?**
Yes, as a carefully scoped chapter, in the judgement of this report. It has a clean controlled design
(identical mean and v_lat, a constant control, the ZI effect separated), a pre-registered selection on
held-out days, proper scoring with day-level inference, and a transparent account of where and why it
fails. The claims should stay modest: a ~0.4 % CRPS gain, the reverse-flow failure, and the open level
calibration. The natural continuation is the combination with calibration and correlation.

## 16. Audit (specification section 10)

| check | evidence |
|---|---|
| no data leakage / correct day separation | split identical to the pilot (`split/days.csv`; test `test_split_is_the_pilot_split`). Selection, CV, learning curve and fold fits use only days 7, 26, 44, 338, 357 (`test_selection_used_only_the_variance_model_days`). Test predictions are produced after the spec is frozen and read back from JSON. Exception: the exploratory output disclosed in section 7 |
| correct ZI identification | element/topology rule plus power-flow verification (`zero_injection/verification.json`; tests on a toy network and on the SimBench network) |
| exact P = Q = 0, no noise on known zeros | ZI columns are constant 0 before and after scaling; checked at runtime in the pipeline, `test_zero_injection_inputs_*`, `test_scaler_keeps_known_zeros_exactly_zero_and_rbf_ignores_them`, `test_zero_injection_inputs_are_exact` |
| consistent ZI treatment across configurations | A, B and C use one GP and one input matrix; A0 is the explicitly labelled historical reference |
| no modification of the ground truth | ground truth comes from the unchanged `ground_truth` module; ZI verification only reads it |
| correct variance decomposition | v_lat and w_i exported separately in physical units (×s_i²); the pilot's σ is reproduced to 10⁻¹⁰ (`models/pilot_reproduction.json`); NLPD reproduced from exported components (`test_configurations_share_mean_and_latent_variance`) |
| normalization | StandardScaler zero-variance rule documented and tested; feature standardization fitted within CV folds |
| positive residual variances | exp form; pipeline asserts finite, positive w for every configuration and dataset; tests with extreme inputs |
| identical means and latent variances (A, B, C) | the same arrays are passed (identity asserted in the pipeline); identical MAE, RMSE and bias in the exports (test) |
| consistent bus ordering | one bus order from the layout, exported in the manifest; the dashboard checks the prediction order against it |
| reproducibility | fixed seeds; deterministic GP fits; the complete from-scratch rerun reproduced the earlier run (same hyperparameters, same frozen-spec hash); manifest with commit and package versions |
| numerical stability | analytic gradients checked against finite differences; L-BFGS-B convergence recorded; intercept guard never active; clipping |
| temporal dependence | day-blocked CV; all test comparisons with day as the unit (bootstrap, t and Wilcoxon over days) |
| no double counting | w_i(x) replaces w_i (tests `test_residual_variance_replaces_the_constant_noise`, NLPD reconstruction) |
| no calibration, no cross-bus correlation | the package imports neither `calibration` nor `covariance` (AST test); only marginal Gaussian scores are evaluated |
| no test-driven model selection | the spec hash in the manifest equals the frozen file; sensitivity variants were frozen before testing and reported, not selected |

## 17. Reproduction

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/run_heteroscedastic_experiment.py          # about 3 minutes on CPU; refits both GPs
python -m pytest -q
```

Open `results/heteroscedastic/winter/dashboard.html` in a browser (self-contained, offline). Static figures
are in `results/heteroscedastic/winter/figures/`.

## References

- Abur, A., Expósito, A. G. (2004). *Power System State Estimation: Theory and Implementation*. Marcel Dekker, New York. ISBN 978-0-8247-5570-6.
- Gneiting, T., Raftery, A. E., Westveld, A. H., Goldman, T. (2005). Calibrated probabilistic forecasting using ensemble model output statistics and minimum CRPS estimation. *Monthly Weather Review* 133(5), 1098–1118.
- Gneiting, T., Balabdaoui, F., Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society B* 69(2), 243–268. doi:10.1111/j.1467-9868.2007.00587.x
- Goldberg, P. W., Williams, C. K. I., Bishop, C. M. (1998). Regression with input-dependent noise: a Gaussian process treatment. *Advances in Neural Information Processing Systems 10* (NIPS 1997), 493–499.
- Harvey, A. C. (1976). Estimating regression models with multiplicative heteroscedasticity. *Econometrica* 44(3), 461–465. JSTOR 1913974.
- Kersting, K., Plagemann, C., Pfaff, P., Burgard, W. (2007). Most likely heteroscedastic Gaussian process regression. *Proceedings of the 24th International Conference on Machine Learning (ICML)*, 393–400. doi:10.1145/1273496.1273546
- Korres, G. N. (2002). A robust method for equality constrained state estimation. *IEEE Transactions on Power Systems* 17(2), 305–314. doi:10.1109/TPWRS.2002.1007897
- Lázaro-Gredilla, M., Titsias, M. K. (2011). Variational heteroscedastic Gaussian process regression. *Proceedings of the 28th International Conference on Machine Learning (ICML 2011)*.
- Levi, D., Gispan, L., Giladi, N., Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in regression tasks. *Sensors* 22(15), 5540. doi:10.3390/s22155540
- Nix, D. A., Weigend, A. S. (1994). Estimating the mean and variance of the target probability distribution. *Proceedings of the IEEE International Conference on Neural Networks (ICNN'94)*, vol. 1, 55–60. doi:10.1109/ICNN.1994.374138
- Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. ISBN 0-262-18253-X.
- Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913–929. doi:10.1111/ecog.02881
- Seitzer, M., Tavakoli, A., Antic, D., Martius, G. (2022). On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks. *International Conference on Learning Representations (ICLR)*. arXiv:2203.09168
- Smyth, G. K. (1989). Generalized linear models with varying dispersion. *Journal of the Royal Statistical Society B* 51, 47–60. doi:10.1111/j.2517-6161.1989.tb01747.x
