# Four-season heteroscedasticity experiment: development and evaluation protocol (v2)

This document fixes the methodology of the corrected four-season experiment **before** any development run
of this protocol and before any test data of any season is accessed. The binding values are in
`src/gpr_calibration/heteroscedastic/seasonal/protocol.py`. Their SHA-256 (`protocol.protocol_hash()`) is
stored in every frozen model file and in the freeze record. The evaluation phase refuses to run if the
protocol, the selection code or a frozen model has changed since the freeze.

Background: the original winter experiment violated the data-separation rule
(`docs/heteroscedasticity_protocol_deviation.md`). This protocol corrects it for the future and documents
what it cannot correct.

## 1. Scope

- **Quantity.** Voltage magnitude `vm_pu`, 43 non-reference target buses, one model per season (winter,
  spring, summer, autumn). Voltage-angle (`va_rel_degree`) models are neither trained, changed nor evaluated;
  their implementations stay in the repository untouched.
- **Fixed parts.** The GP architecture (shared scaled RBF kernel, per-output learned noise, warm start of
  `pipeline.fit_gp`) and the zero-injection (ZI) input treatment of the winter experiment (buses 2, 15, 18,
  38, identified topologically and verified against the power flow of every season's development steps).
- **Excluded.** Cross-bus correlation, additional calibration, uncertainty propagation and other
  architectural changes.
- **Separate earlier experiment.** The original winter experiment (`results/heteroscedastic/winter/`,
  package `gpr_calibration.heteroscedastic`) is kept unchanged. The new experiment writes only to
  `results/heteroscedastic_seasonal/` and to its own caches.

## 2. Data roles and isolation

Each season's 30 PhI-GPR training days are split with the block-centre rule of the calibration pilot
(`timeline.calibration_split`):

| season | GP-training days | variance-model days | test days |
|---|---:|---|---:|
| winter | 25 | 7, 26, 44, 338, 357 | 61 (previously inspected) |
| spring | 25 | 67, 86, 105, 124, 143 | 62 (one 92-step DST day) |
| summer | 25 | 159, 178, 197, 216, 235 | 62 |
| autumn | 25 | 251, 270, 288, 307, 326 | 61 |

GP-training and variance-model days together are the *development days*. The autumn DST day (304, 100 steps)
is a GP-training day.

**Code-level isolation** (`seasonal/isolation.py`, `seasonal/data.py`):

- `development_split` returns only development days; test days are not part of the object.
- Every power-flow or dataset request passes `check_request`:
  - a development request that contains any non-development day raises `TestDataAccessError`;
  - a test request raises unless the test data were unlocked;
  - inside the `development_phase` context the test data cannot be unlocked at all.
- `unlock_test_data` accepts only the record returned by `freeze.verify_freeze`. That function checks that:
  - the frozen models of all four seasons and `FREEZE.json` are committed and unchanged;
  - their hashes, the protocol hash and the hashes of the model and selection code match the record;
  - the freeze commit is an ancestor of `HEAD`;
  - no evaluation result was committed at or before the freeze commit.
- The clean power flow runs only on the steps of the requested role and is cached per season and role
  (`outputs/.../heteroscedastic_seasonal/<season>/{development,test}/`). The development phase therefore
  neither computes nor reads a test-day power flow.
- The development phase reads nothing from `results/heteroscedastic/` (the earlier experiment) or from any
  evaluation directory. Automated tests check this, including an AST scan of the development modules and a
  recording fake power flow (`tests/test_seasonal_isolation.py`).

**Commit order.** The commits must follow this order, and `verify_freeze` checks it:

1. (A) protocol, code and this document;
2. development runs of all four seasons;
3. (B) frozen models;
4. (F) `FREEZE.json`;
5. (C) evaluation code;
6. evaluation run;
7. results.

## 3. Variance model

### 3.1 Predictive distribution

For bus *i* and input *x*, the GP of a season gives:

- the mean μ_i(x);
- the latent variance v_lat,i(x) = s_i² · v_lat^norm(x), where s_i is the target standard deviation of the
  GP's output normalization;
- the learned constant residual variance w0_i = s_i² · w_i^norm.

The predictive distribution is

  y_i | x ~ N(μ_i(x), v_lat,i(x) + w_i(x)),

with variances in p.u.². The configurations differ **only** in w_i(x). The mean and the latent variance are
the same arrays in A, B, C, D1 and D2.

### 3.2 Log-linear residual variance

  log w_i(x) = log w0_i + c_i + z(x)ᵀ(γ + δ_i)

- z(x) is the vector of standardized features. Centre and scale come from the fitting days. Each feature is
  clipped to its fitting-day range, so a test input outside that range gets the boundary multiplier.
- Structures:
  - **shared**: δ_i = 0;
  - **partial**: γ plus penalized bus deviations δ_i;
  - **independent**: γ = 0, only δ_i.

The model is a multiplicative (log-link) dispersion model (Harvey 1976; Smyth 1989). The parameters minimize
the penalized Gaussian negative log-likelihood on the residuals e = y − μ:

  J = mean_{t,i} ½[log(v_lat + w) + e²/(v_lat + w)] + λ_int·mean_i c_i² + λ_shared·|γ|² + λ_dev·mean_i |δ_i|²

The level penalty λ_int interpolates between two limits:

- λ_int = ∞ (**anchored**): c_i = 0, the GP's level w0_i is kept and only the shape is learned;
- λ_int = 0 (**direct**): the level is re-estimated on the five days.

**C** is the direct constant model (no features, λ_int = 0). B and C **replace** w0_i; they never add a term to
it. In B, w_i(x) is a positive multiplicative function of w0_i.

### 3.3 Two-stage instead of integrated heteroscedastic GP

Integrated heteroscedastic GPs model log w(x) as a second GP and re-fit everything jointly:

- the MCMC treatment of Goldberg et al. (1998);
- the "most likely" heteroscedastic GP of Kersting et al. (2007);
- the variational heteroscedastic GP of Lázaro-Gredilla & Titsias (2011).

Joint estimation re-weights the training points. It therefore changes the kernel hyperparameters and the
predictive mean. That would violate the preservation requirement, and it would mix a mean effect into the
A-vs-B comparison. The two-stage model keeps the GP exactly and learns w(x) post hoc on the variance-model
days, which the GP did not see. It does not learn w(x) from training residuals, which the GP partly
interpolates and which would understate the residual variance.

The price of the two-stage model:

- The mean is not re-weighted towards low-noise points, so it is not the heteroscedastic posterior mean.
- Only five days inform w(x).

Both are limitations of design, accepted because the experiment asks whether input-dependent *residual
variance* helps with the mean held fixed.

### 3.4 Candidate features (unchanged)

The candidates are the six features defined before the winter deviation, computed from the ZI-treated noisy
inputs (`variance_model.operating_features`, `feature_tensor`):

- `p_sum`, `q_sum`: summed measured active and reactive injections;
- `v_mean`, `v_spread`: mean and range of the measured voltages;
- `p_min`: the most negative measured active injection;
- `log_v_lat`: the log latent variance of the bus.

The candidate set **includes all 63 non-empty subsets**. An exhaustive set requires no judgement and can
therefore carry no information from inspected data.

No feature was added. Time-of-day, reverse-flow indicators or PV-specific features might be useful, but the
idea of adding them comes partly from the inspected and evaluated winter test days (time-of-day z² pattern,
reverse-flow failure of the original B). Adding them would carry test-derived knowledge into the new
selection.

## 4. Selection (development data only)

All scores are leave-one-variance-model-day-out (LODO, 5 folds) mean NLPD of the held-out day. Feature
scaling and clipping ranges are fitted inside each fold. Days, not time steps, are the resampling unit
because errors are strongly autocorrelated in time and about 69 % of the squared error is common to all
buses at a step (Roberts et al. 2017; Bergmeir & Benítez 2012).

- **Stage A (level).** Constant models over λ_int ∈ {0, 10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, ∞}; λ_int* = the CV
  minimum.
- **Stage B (input dependence).** Each of the 63 feature sets is combined with each intercept treatment:
  - anchored (∞);
  - direct (0);
  - the Stage-A value, if it is finite and non-zero.

  For each combination, three penalty paths run over the full slope path 10⁻⁵ … 10² (one value per decade):
  - **shared**: λ_shared over the path, take the CV minimum;
  - **partial**: λ_shared fixed at the shared optimum, λ_dev over the path, take the CV minimum;
  - **independent**: λ_dev over the path, take the CV minimum.

  Each (feature set, structure, treatment) at its CV-optimal penalty is one *model class*.
- **B.** The simplest class whose mean paired day-wise NLPD difference to the best class is at most one SE.
  Simplicity is ordered by:
  1. structure (shared < partial < independent);
  2. number of features;
  3. anchoring (anchored < Stage-A level < direct);
  4. CV score;
  5. label.
- **D1 (diagnostic).** The best class.
- **C.** The direct constant refit.
- **Development verdict.** Heteroscedasticity is "supported on the development data" if B beats the constant
  model with the same intercept treatment by more than one SE of the paired LODO day differences.

### 4.1 Continuous penalties: CV minimum instead of the one-SE rule

The original rule took the largest penalty within one SE of the best. On the winter variance-model days its
result moved with the upper end of the penalty grid (0.1 → 1.0, slope −0.229 → −0.057; deviation document
§4). A rule whose result depends on an arbitrary grid bound cannot be pre-registered meaningfully.

A synthetic simulation compared the candidate rules (`seasonal/penalty_study.py`; results in
`results/heteroscedastic_seasonal/protocol/penalty_rule_simulation_*.csv`):

- **Production estimator.** Anchored shared slope with LODO CV.
- **Data.** 5 fit days, 96 steps and 43 buses. The generator settings come from the winter *development*
  days: common-mode share 0.69, AR(1) errors, day-level log-variance noise, latent share ≈ 5 %.
- **Scenarios.** Six, with the true slope γ ∈ {0, 0.1, 0.2, 0.35}, one without day-level noise, and one with
  bus-specific slopes.
- **Evaluation.** 200 replicates each, scored on 40 fresh days.

Mean NLPD excess over the oracle (lower is better):

| scenario | γ | constant | CV minimum | one-SE, grid ≤ 0.1 | one-SE, grid ≤ 1 | one-SE, full grid |
|---|---:|---:|---:|---:|---:|---:|
| no effect | 0 | **0** | 0.00155 | 0.00183 | 0.00049 | 0.00039 |
| weak | 0.1 | 0.00238 | 0.00255 | 0.00236 | **0.00197** | 0.00235 |
| moderate | 0.2 | 0.00919 | 0.00479 | **0.00285** | 0.00549 | 0.00707 |
| moderate, no day-level noise | 0.2 | 0.00930 | 0.00441 | **0.00303** | 0.00551 | 0.00685 |
| moderate, bus heterogeneity | 0.2 | 0.01173 | 0.00760 | **0.00591** | 0.00824 | 0.00965 |
| strong | 0.35 | 0.03007 | 0.00863 | **0.00722** | 0.01375 | 0.01647 |
| maximum regret over scenarios | | 0.02285 | 0.00195 | **0.00183** | 0.00653 | 0.00924 |

(Regret: the excess over the best rule in each scenario.)

What the table shows:

- **One-SE on the full grid over-shrinks** whenever there is an effect. In the strong scenario it is about
  twice as far from the oracle as the CV minimum.
- **Its "advantage" without an effect is small.** It protects only against an effect of size zero (0.0004
  vs 0.0016).
- **The truncated one-SE rules** do well only because their truncation happens to sit near the optimal
  penalty of these scenarios. Their performance is a property of the grid, not of the rule.
- **The CV minimum** has almost the smallest maximum regret (0.00195 vs 0.00183) and does not depend on the
  grid bound, provided the path covers both limits, which it does: 10⁻⁵ ≈ unpenalized, 10² ≈ constant.
- **Conclusion.** The CV minimum is chosen for continuous penalties.

This agrees with the literature:

- The one-SE rule is a heuristic for parsimony among *discrete* models of different complexity (Breiman et
  al. 1984; Hastie et al. 2009, §7.10).
- Its standard error is unreliable for small numbers of folds (Chen & Yang 2021).
- Under-penalization by CV-min in this setting is limited because each class has one or a few penalty values
  and the loss is smooth in λ.

The boundary flag `penalty_at_path_boundary` is reported for every class.

### 4.2 Discrete model classes: one-SE parsimony

There are 378 to 567 classes per season, scored on 5 folds. Picking the best of many noisily estimated
scores is optimistic and over-fits the selection criterion (Cawley & Talbot 2010; Varma & Simon 2006). The
one-SE rule over *classes* counters this by preferring the simplest class that is not distinguishably worse.
That is the setting the rule was designed for. The CV-best class D1 is reported as a diagnostic, so the
effect of the parsimony rule is visible on the test days.

### 4.3 Seasonal independence of the selection

Every season runs the identical protocol on its own development data. The winter selection is not imposed
on any other season. No parameter, feature or structure is shared across seasons.

## 5. Evaluation plan (pre-registered)

The evaluation runs once, after the freeze, on all test days of all four seasons. Nothing in sections 3–4 is
changed after it. Weaknesses found are reported as limitations.

**Configurations.**

| configuration | residual variance | role |
|---|---|---|
| A | w0_i (GP) | baseline |
| B | selected w_i(x) | treatment |
| C | direct constant refit | control for "re-estimating the level" |
| D1 | CV-best class | diagnostic: effect of the parsimony rule |
| D2 | B rescaled by one scalar per season so that the mean predictive variance over the season's test predictions equals A's | diagnostic: input dependence at A's global width |

D2 uses predicted variances only, never test errors. B − D2 isolates the global width change of B; D2 − A
isolates the redistribution of width.

**Primary endpoint.** Per season, the mean NLPD difference B − A over all 43 buses and all test steps.

- The unit of inference is the date-ordered series of daily mean differences.
- Two-sided test: Newey–West (Bartlett) HAC standard error with lag floor(4 (n/100)^(2/9)) (Newey & West
  1987, 1994), Diebold–Mariano form (Diebold & Mariano 1995).
- Holm correction over the four seasons (Holm 1979), α = 0.05.
- Confidence intervals: moving-block bootstrap of days (Künsch 1989), block length round(n^(1/3)) (Hall et
  al. 1995), 5000 replicates, seed 20261207.

The *untouched-data* conclusion uses spring, summer and autumn. Winter is reported separately as a
re-analysis of inspected data (§6).

**Secondary analyses.** Reported in full but not used for confirmatory claims.

- **Contrasts.** B − C, C − A, D2 − A, B − D2, D1 − A.
- **Scores.** CRPS, coverage (50, 90, 95 %), mean 95 % width, z RMS, MAE, RMSE.
- **Scopes.** All buses, measured and unmeasured buses, and each bus.
- **Diagnostics.**
  - standardized residuals;
  - latent share of the predictive variance;
  - multiplier distributions;
  - temporal variability of σ (within-day SD of log σ);
  - error–σ association (Spearman ρ within bus);
  - day-level lag-1 autocorrelation and effective sample size.
- **Operating-condition strata.** Thresholds come from the season's development days (frozen in
  `frozen_models.json`), never from test data:
  - load tertiles;
  - minimum-voltage tertiles (low voltage = lowest tertile);
  - PV zero / low / high (high = above the development median of positive PV);
  - reverse power flow;
  - time-of-day blocks (0–6, 6–12, 12–18, 18–24 h).
- **Reverse power flow.** Primary definition: active power at the HV side of the MV/LV transformer below
  zero (`res_trafo.p_hv_mw < 0`, clean power flow). The aggregated net LV injection (sum of `res_bus.p_mw`
  over the target buses below zero) is reported beside it with an agreement table. Strata with few steps are
  reported with their counts and their number of distinct days.
- **Overall.** All seasons pooled: per-season daily differences, with the stratified bootstrap by season.

**Reporting rules.**

- All seasons and all strata are reported, including those where B is worse.
- The GP of each season is rebuilt from its development data. It must reproduce the frozen hyperparameters
  and the hashes of the development predictions before any test prediction is made.

## 6. Independence of the test data (audit before development)

| data | status | evidence |
|---|---|---|
| winter test days (61) | **inspected and fully evaluated** in the original winter experiment | deviation document; `results/heteroscedastic/winter/` |
| spring, summer, autumn test days | never loaded, computed or evaluated in this repository or session | no ground-truth cache or result of these seasons exists in `outputs/` or `results/`; `ENABLED_SEASONS = ["winter"]` in the pilot; git history contains no other-season result |
| all seasons, upstream | the GP architecture, input design, noise model and 30-day training rule come from PhI-GPR, where all seasons were evaluated | `PROVENANCE.md`; PhI-GPR cannot be audited from here |

Consequences:

1. **Spring, summer and autumn** are untouched with respect to the variance-model development of this
   repository. They are **not** independent of the upstream GP design, which was developed in a project that
   evaluated all seasons. Claims about the *heteroscedastic layer* on these seasons are confirmatory. Claims
   about the *absolute* level of GP performance are not.
2. **Winter** is a re-analysis. The corrected winter models are developed without test access, but the test
   days were inspected before and the designer of this protocol knew the original winter test results.
   Re-running winter does not remove the original violation.
3. **Knowledge transfer.** The protocol designer knew from the original winter test evaluation that:
   - an anchored shared `v_mean` slope at λ = 0.1 improved NLPD and CRPS;
   - it failed under reverse power flow;
   - a level miscalibration remained.

   Choices that this knowledge could have influenced:
   - **CV minimum for the penalty.** On the winter development days it reproduces λ = 0.1; the test result at
     λ = 1 was never computed. The choice is justified by the synthetic study (§4.1), but it cannot be shown
     to be independent of that knowledge.
   - **No new features.** A conservative choice, made against using the knowledge.
   - **D2 and the reverse-flow analyses.** Requested by the user, diagnostic only.

## 7. Seeds and determinism

- **Measurement noise.** The pilot's day-wise seeds (training and variance-model days: training seed; test
  days: test seed).
- **Other seeds.** Bootstrap seed fixed (§5). GP fits are deterministic given the data, and the checkpoints
  are cached.
- **Hashes.** Development predictions, training inputs and targets and the fitted residual variances are
  hashed in `frozen_models.json`.

## References

- Bergmeir, C., Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation.
  *Information Sciences* 191, 192–213.
- Breiman, L., Friedman, J. H., Olshen, R. A., Stone, C. J. (1984). *Classification and Regression Trees*.
  Wadsworth.
- Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in
  performance evaluation. *JMLR* 11, 2079–2107.
- Chen, Y., Yang, Y. (2021). The one standard error rule for model selection: does it work? *Stats* 4(4),
  868–892. doi:10.3390/stats4040051
- Diebold, F. X., Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
  Statistics* 13(3), 253–263.
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*
  102(477), 359–378.
- Goldberg, P. W., Williams, C. K. I., Bishop, C. M. (1998). Regression with input-dependent noise: a Gaussian
  process treatment. *NIPS 10*, 493–499.
- Hall, P., Horowitz, J. L., Jing, B.-Y. (1995). On blocking rules for the bootstrap with dependent data.
  *Biometrika* 82(3), 561–574.
- Harvey, A. C. (1976). Estimating regression models with multiplicative heteroscedasticity. *Econometrica*
  44(3), 461–465.
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
  Statistics* 6(2), 65–70.
- Kersting, K., Plagemann, C., Pfaff, P., Burgard, W. (2007). Most likely heteroscedastic Gaussian process
  regression. *ICML*, 393–400.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics* 17(3), 1217–1241.
- Lázaro-Gredilla, M., Titsias, M. K. (2011). Variational heteroscedastic Gaussian process regression.
  *ICML*.
- Newey, W. K., West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica* 55(3), 703–708.
- Newey, W. K., West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of
  Economic Studies* 61(4), 631–653.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical,
  or phylogenetic structure. *Ecography* 40(8), 913–929.
- Smyth, G. K. (1989). Generalized linear models with varying dispersion. *JRSS B* 51, 47–60.
- Varma, S., Simon, R. (2006). Bias in error estimation when using cross-validation for model selection.
  *BMC Bioinformatics* 7, 91.
