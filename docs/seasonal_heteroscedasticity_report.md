# Input-dependent residual variance for the |V| estimator in four seasons: corrected protocol and evaluation

Branch `experiment/seasonal-heteroscedasticity` (from `experiment/winter-heteroscedasticity`). Quantity:
voltage magnitude `vm_pu` at the 43 non-reference buses of the SimBench LV network `1-LV-semiurb4--2-sw`.
Voltage angles are not part of this experiment.

Related documents:

- `docs/seasonal_heteroscedasticity_protocol.md`: the binding protocol (v2), written and committed before
  any development run and before any test access.
- `docs/heteroscedasticity_protocol_deviation.md`: the data-separation violation of the original winter
  experiment and the development-only robustness checks.
- `docs/heteroscedasticity_report.md`: the original winter experiment, kept unchanged apart from a
  correction note in its §7.
- `results/heteroscedastic_seasonal/REPORT.md`: the generated result tables of this experiment.

## 0. Summary

**Result.** One variance model per season was selected on development days only and frozen before any test
access. In all four seasons, the input-dependent residual variance B has a lower test NLPD than the
homoscedastic GP A:

| season | test data | B − A NLPD (HAC SE) | Holm p | days B better | B − A CRPS | 95 % coverage A → B | 95 % width B / A |
|---|---|---:|---:|---:|---:|---:|---:|
| winter | **inspected before** (re-analysis) | −0.0228 (0.0070) | 0.0035 | 48/61 | −0.40 % | 93.6 → 94.0 % | +0.6 % |
| spring | untouched | −0.0349 (0.0078) | 1.0·10⁻⁴ | 45/62 | −0.43 % (p 0.06) | 94.0 → 94.5 % | +4.2 % |
| summer | untouched | −0.0313 (0.0051) | 2.2·10⁻⁷ | 50/62 | −0.64 % | 94.2 → 95.2 % | +3.7 % |
| autumn | untouched | −0.0220 (0.0068) | 0.0035 | 48/61 | −0.64 % | 94.1 → 94.5 % | −0.6 % |

Pooled over the three untouched seasons, B − A NLPD is −0.0294 (SE 0.0038, 95 % CI −0.0366 … −0.0214).

**What the improvement consists of.**

- **Not the level.** The constant refit C is worse than A in every season (C − A NLPD +0.003 to +0.004).
- **Mostly redistribution.** D2, which has B's shape at A's mean width, captures most of the gain
  (D2 − A: −0.021, −0.016, −0.028, −0.020). The exception is spring: there B is also about 25 % wider than A
  in residual variance, and that global widening accounts for about half of its gain (B − D2 −0.019).
- **Real, but over-steep at the top.** A model-free check confirms that A's squared standardized errors rise
  where B predicts more variance. In spring, summer and autumn, however, B's largest multipliers
  (predicted ratio 1.9–2.9 in the top decile) are larger than the error increase they target. z² under B
  falls to about 0.7 there, so B over-widens its widest intervals.

**Failures and negative results.**

- **Winter reverse flow.** The winter failure under reverse power flow reappears in the re-analysis:
  +0.23 nats on 86 steps over 9 days, with a CI that touches 0. It does not appear in the untouched
  seasons, whose variance-model days contain reverse flow.
- **Medium-load steps.** B is worse than A on medium-load steps in all three untouched seasons
  (+0.02 to +0.04).
- **Low-voltage steps.** B does not improve the low-voltage tertile in spring or summer, and is worse there
  in autumn (+0.028).
- **The parsimony rule cuts both ways.** The CV-best class D1 was better than B in winter and summer and
  worse in spring and autumn. In autumn it gave no gain at all.

**Winter.** The corrected protocol selects the same winter B and C as the original experiment. The winter
result therefore reproduces the original numbers exactly. That is a re-analysis of inspected data and does
**not** repair the original violation (§9).


## 1. Why this experiment exists

The original winter experiment asked whether an input-dependent residual variance w_i(x) improves the
probabilistic |V| predictions of the frozen PhI-GPR-style GP. Its selection code was written after a scratch
script had printed test-day statistics: feature distributions, mean z² by feature quintile and time of day,
daily z² dispersion and error-structure shares. Its penalty rule took the largest penalty within one SE of
the best, and that penalty moved with the upper end of the grid. Both points are documented in the
deviation document. The original winter test result is therefore not a clean held-out evaluation.

This experiment:

1. fixes a protocol (features, model family, regularization, selection rule, evaluation plan) before any
   development run;
2. develops one variance model per season on that season's development days only, behind code-level
   isolation;
3. freezes and commits all four models, with their learned parameters and hashes, before any test access;
4. evaluates them once on all test days of the four seasons;
5. reports winter as a re-analysis of previously inspected data and spring, summer and autumn as the
   untouched-data evaluation.

Re-running winter under the corrected protocol does **not** remove the original violation. The winter test
days were inspected, and the designer of the corrected protocol knew the original winter test results (§2.2).

## 2. Data and the status of each season's test data

### 2.1 Split

Each season's 30 PhI-GPR training days are split with the block-centre rule of the calibration pilot. The
remaining days of the season are test days.

| season | GP-training days | variance-model days | test days | status of the test days |
|---|---:|---|---:|---|
| winter | 25 | 7, 26, 44, 338, 357 | 61 | **inspected** and fully evaluated in the original experiment |
| spring | 25 | 67, 86, 105, 124, 143 | 62 (one 92-step DST day) | never loaded in this repository before the evaluation |
| summer | 25 | 159, 178, 197, 216, 235 | 62 | never loaded in this repository before the evaluation |
| autumn | 25 | 251, 270, 288, 307, 326 | 61 | never loaded in this repository before the evaluation |

The GP-training and variance-model days together are a season's *development days*.

### 2.2 Were the other seasons' test data used before?

The question was checked before any development run (protocol §6):

- `outputs/` held only the winter ground-truth cache and the winter checkpoints. No spring, summer or autumn
  power flow, prediction or result existed.
- The calibration pilot ran with `ENABLED_SEASONS = ["winter"]`. The git history contains no result of
  another season.
- In this repository, the spring, summer and autumn test days had therefore never been loaded, computed or
  evaluated.

Two qualifications remain:

- **Upstream.** The GP architecture, the input design, the noise model and the 30-day training rule come
  from PhI-GPR, where all seasons were evaluated. That project cannot be audited from here. The three
  seasons are untouched with respect to the *variance-model* development of this repository. They are not
  independent of the *GP design*, so claims about absolute GP accuracy are not confirmatory.
- **Knowledge transfer from winter.** The protocol designer knew three results from the original winter
  evaluation:
  - an anchored shared `v_mean` slope improved NLPD and CRPS;
  - it failed under reverse power flow;
  - a level miscalibration remained.

  To limit this influence, no feature was added (time of day, reverse-flow indicators and PV features were
  deliberately left out) and the candidate feature set was made exhaustive (all 63 subsets of the six
  features defined before the deviation). The switch to the CV minimum for the penalty was decided by a
  synthetic simulation (§5.2). It cannot be shown to be independent of the winter knowledge.

## 3. Model and mathematics

### 3.1 Predictive distribution

For season s, bus i and input x, the frozen GP gives the mean μ_i(x), the latent variance v_lat,i(x) and the
learned constant residual variance w0_i. With the output normalization y_norm = (y − m_i)/s_i:

- v_lat,i(x) = s_i² · v_lat^norm(x);
- w0_i = s_i² · w_i^norm.

Both are in p.u.². The predictive distribution of every configuration is

  y_i | x ~ N(μ_i(x), v_lat,i(x) + w_i^(k)(x)),   k ∈ {A, B, C, D1, D2}.

Only w^(k) differs. μ and v_lat are the same arrays in all configurations. The evaluation checks this per
season, and checks that v_lat + w0 reproduces the GP's own predictive variance to a relative deviation
below 10⁻⁹.

### 3.2 Log-linear residual variance

  log w_i(x) = log w0_i + c_i + z(x)ᵀ(γ + δ_i)

- z(x) holds the standardized features. Centre, scale and clipping range are fitted on the variance-model
  days of the season, inside each CV fold on its four training days.
- The structure is one of:
  - **shared**: δ_i = 0;
  - **partial**: γ plus penalized deviations δ_i;
  - **independent**: γ = 0.
- The intercept treatment is one of:
  - **anchored**: λ_int = ∞, so c_i = 0 and the GP's level is kept;
  - **direct**: λ_int = 0, so the level is re-estimated;
  - an intermediate λ_int from Stage A.

This is a multiplicative-heteroscedasticity (log-link dispersion) model (Harvey 1976; Smyth 1989). The
parameters minimize the penalized Gaussian negative log-likelihood of the frozen GP's errors e = y − μ on
the variance-model days:

  J = mean_{t,i} ½[log(v_lat + w) + e²/(v_lat + w)] + λ_int·mean_i c_i² + λ_shared·|γ|² + λ_dev·mean_i |δ_i|².

Properties:

- **Latent variance included.** v_lat enters every term. Squared errors are not regressed on directly, and
  v_lat is not subtracted from them.
- **Positivity.** w > 0 by construction (exp). At prediction, features outside the fitting range are clipped
  to it, so a test input beyond the development range gets the boundary multiplier and never an
  extrapolated one.
- **Replacement, not addition.** w_i(x) replaces w0_i; it is not added to it. For the anchored shared
  model, w_i(x) = w0_i · exp(γ z(x)).

### 3.3 Configurations

| configuration | w_i(x) | role |
|---|---|---|
| A | w0_i | homoscedastic GP with the ZI input treatment (baseline) |
| B | the class chosen by the protocol's one-SE rule | heteroscedastic treatment |
| C | direct constant refit (no features, λ_int = 0) | control: re-estimating the level alone |
| D1 | the CV-best class | diagnostic: cost or gain of the parsimony rule |
| D2 | κ_s · w_B,i(x) with one scalar κ_s per season | diagnostic: input dependence at A's global width |

κ_s = mean(w0)/mean(w_B) over the season's test predictions. Because v_lat is common to all configurations,
this makes the mean predictive variance of D2 equal to A's. D2 uses predicted variances only, never test
errors. The contrast B − D2 isolates the global width change of B, and D2 − A isolates the redistribution of
width over inputs.

### 3.4 Zero-injection buses

Buses 2, 15, 18 and 38 carry no load or generation. Their P and Q inputs are exact zeros in every
configuration, as in the original winter experiment. The zero injections are verified against the clean
power flow of each season's development steps (`zero_injection_development.json`).

## 4. Integrated vs two-stage heteroscedastic GP

| | integrated heteroscedastic GP | two-stage model (this experiment) |
|---|---|---|
| examples | Goldberg et al. (1998), MCMC; Kersting et al. (2007), "most likely" GP; Lázaro-Gredilla & Titsias (2011), variational | dispersion regression on a frozen predictor (Harvey 1976; Smyth 1989), post-processing in the spirit of EMOS (Gneiting et al. 2005) |
| noise model | second GP on log r(x) inside K + diag(r) during training | log-linear w_i(x) fitted after the GP on held-out days |
| effect on the mean | training points are re-weighted, so μ, v_lat and the kernel hyperparameters change | μ, v_lat and the hyperparameters are exactly those of A |
| data for the noise model | training residuals, which the GP partly interpolates | 5 variance-model days the GP did not see |
| what w(x) estimates | aleatoric noise under the joint model | the predictive error variance of a fixed predictor on new days: observation noise, unresolved model error and conditional bias of μ |

The two-stage model was required, because the GP's mean and latent variance had to stay unchanged. It is
also the only design under which A and B differ in the residual variance alone. Its costs:

- the mean is not the heteroscedastic posterior mean;
- v_lat is still computed under the homoscedastic training assumption;
- only five days inform w(x).

## 5. Selection and regularization

### 5.1 Protocol v2

All scores are leave-one-variance-model-day-out (5 folds) mean NLPD on the held-out day. The day is the
resampling unit because errors are strongly autocorrelated and largely common to all buses at a step.

1. **Stage A (level).** Constant models over λ_int ∈ {0, 10⁻⁴, …, 1, ∞}; λ_int* is the CV minimum.
2. **Stage B (shape).** Every one of the 63 feature subsets × intercept treatment (anchored, direct, and
   λ_int* if it is finite and non-zero) × structure. Each combination runs a penalty path over 10⁻⁵ … 10²,
   one value per decade:
   - **shared**: λ_shared at its CV minimum;
   - **partial**: λ_shared fixed at the shared optimum, λ_dev at its CV minimum;
   - **independent**: λ_dev at its CV minimum.

   Each combination at its CV-optimal penalty is one model class.
3. **B** is the simplest class within one SE (paired day-wise differences) of the best class. Simplicity is
   ordered by structure, then number of features, then anchoring, then CV score.
4. **D1** is the best class.
5. **C** is the direct constant.

The protocol hash (`protocol.protocol_hash()`) is stored in every frozen model file.

### 5.2 Why the penalty rule changed

The original rule (largest penalty within one SE) was not robust. On the winter variance-model days,
widening the grid from ≤ 0.1 to ≤ 1 moved the selected penalty from 0.1 to 1.0 and shrank the slope from
−0.229 to −0.057 (deviation document §4). A synthetic study with generator settings from the winter
development days compared the rules over six scenarios (protocol §4.1):

- the CV minimum had a maximum regret of 0.00195 nats;
- the one-SE rule on the full grid had 0.00924, because it over-shrinks whenever there is an effect;
- the one-SE rules on truncated grids did well only because their truncation sat near the optimum of those
  scenarios.

The CV minimum does not depend on the grid's upper bound, provided the path spans both limits.

The one-SE rule is kept where it was designed for: choosing among *discrete* classes of different
complexity, where picking the best of several hundred noisy CV scores is optimistic (Cawley & Talbot 2010;
Varma & Simon 2006).

### 5.3 What was fixed before any test access

The following were committed and hashed before the freeze:

- the feature set and its standardization and clipping;
- the model family, the penalty paths and the selection rules;
- the evaluation plan: configurations, primary endpoint, tests, strata, thresholds and seeds.

The strata thresholds (load, minimum-voltage and PV levels) come from each season's development steps and
are stored in `frozen_models.json`.

## 6. Isolation, freeze and the single evaluation

**Code-level isolation** (`seasonal/isolation.py`, `seasonal/data.py`; protocol §2):

- the development split object holds no test day;
- every power-flow or dataset request is checked: a development request with any non-development day
  raises, and a test request raises unless the test data were unlocked;
- inside `development_phase()` the test data cannot be unlocked;
- `unlock_test_data` accepts only the record returned by `freeze.verify_freeze`;
- the clean power flow is computed and cached per season *and role*, so the development phase never
  computes a test-day power flow;
- the development modules read nothing from the earlier experiment's results. An AST scan, a recording fake
  power flow and path checks enforce this in `tests/test_seasonal_isolation.py`.

**Freeze verification** (`seasonal/freeze.py`):

- the frozen models of all four seasons and `FREEZE.json` are committed and unchanged;
- their SHA-256 hashes, the protocol hash and the hashes of the model, selection and data code match the
  record;
- the freeze commit is an ancestor of `HEAD`;
- no evaluation result existed at or before the freeze commit.

**Before any test prediction**, the evaluation rebuilds each season's GP from its development data. It
checks the frozen hyperparameters and the hashes of the development predictions. The residual-variance
models are rebuilt from their stored parameters, without refitting.

**Commit chain.**

| commit | content |
|---|---|
| `fc3d808` (A) | protocol v2, isolation and development code, protocol document |
| `69be3aa` (B) | development results and frozen models of all four seasons |
| `c6f4a9a` (F) | `FREEZE.json`, pushed before any test access |
| `c2fea00` (C) | evaluation, inference and presentation code, pushed before the evaluation ran |
| `2687c9f` | results of the single evaluation run, committed unchanged |

After the evaluation, only presentation code changed, in figure labels, axis ticks and dashboard tables.
The models, the protocol and the analysis code did not change.

One defect was found and fixed **before** the freeze. The git pathspec that checks "no evaluation result
committed before the freeze" (`results/.../*/evaluation`) matched no file inside the directories, so the
check could never fail. It now uses `…/*/evaluation/*` and `…/overall/*`, and a regression test checks it.

## 7. Development results (development days only)

| season | λ_int* (Stage A) | classes / within one SE | selected B | slopes γ (per SD) | D1 (CV-best) | development verdict: B − matched constant, LODO NLPD (SE) |
|---|---|---:|---|---|---|---|
| winter | ∞ | 378 / 270 | shared `v_mean`, anchored, λ_shared 0.1 | −0.229 | partial `p_sum+v_mean+p_min+log_v_lat`, anchored | −0.014 (0.010), 4/5 days |
| spring | ∞ | 378 / 26 | shared `p_sum+v_mean+log_v_lat`, anchored, λ_shared 10⁻⁵ (path boundary) | −1.50, −1.47, +0.24 | partial `p_sum+v_mean+v_spread+log_v_lat`, anchored | −0.047 (0.009), 5/5 |
| summer | ∞ | 378 / 92 | shared `q_sum+log_v_lat`, anchored, λ_shared 0.1 | +0.19, +0.26 | partial `p_sum+q_sum+v_mean+log_v_lat`, anchored | −0.037 (0.012), 5/5 |
| autumn | 1 | 567 / 228 | shared `q_sum`, anchored, λ_shared 0.01 | +0.48 | partial `q_sum+v_spread+p_min`, direct | −0.037 (0.016), 5/5 |

**Common to all four seasons:**

- B is a shared (one slope vector for all buses), anchored model;
- the GP's level w0_i is kept;
- Stage A preferred full anchoring in three seasons, and partial anchoring (λ_int = 1) in autumn;
- heteroscedasticity was "supported on the development data" in every season.

**Different across seasons.** The features differ:

- winter: `v_mean`;
- spring: `p_sum` and `v_mean` with strong negative slopes;
- summer and autumn: `q_sum`, with positive slopes.

Nothing was shared across seasons. The winter model was not imposed on the others; the protocol re-selected
it from the winter development days.

**Spring.** The selected penalty sits at the lower boundary of the path (10⁻⁵, effectively unpenalized). The
two strongly negative slopes belong to correlated features (`p_sum`, `v_mean`). The resulting multipliers
span 0.41–6.3 (1st–99th percentile) on the test days. This is the most aggressive model of the four.

**GP per season** (reproduced exactly in the evaluation; c, ℓ and w0 from the development fit):

| season | c | ℓ | w_i^norm range |
|---|---:|---:|---|
| winter | 11.61 | 37.13 | 0.0200–0.0476 |
| spring | 7.08 | 29.37 | 0.0043–0.0295 |
| summer | 3.38 | 21.35 | 0.0041–0.0405 |
| autumn | 5.38 | 23.06 | 0.0084–0.0401 |

The winter deviation audit (`results/heteroscedastic_seasonal/protocol/winter_deviation_audit.json`) re-ran
the original selection code with grids G0–G4 on the corrected winter development artifacts. It reproduced
every number in the deviation document.

## 8. Test results

All numbers are from `results/heteroscedastic_seasonal/` (tables in `REPORT.md`, figures in `figures/`,
interactive views in `dashboard/index.html`). Differences are "first minus second", so a negative difference
means the first configuration is better. Unless stated otherwise, the scope is all 43 predicted buses.

### 8.1 Statistical treatment

The unit of inference is the date-ordered series of daily mean differences (61–62 days per season), as
pre-registered:

- **Standard error.** Newey–West HAC with lag 3 (floor(4(n/100)^(2/9))).
- **Test.** Two-sided t with n − 1 degrees of freedom.
- **Confidence interval.** Moving-block bootstrap with block length 4 and 5000 replicates.
- **Multiplicity.** Holm correction over the four seasons for the primary endpoint only.
- **Autocorrelation.** The lag-1 autocorrelation of the daily primary differences is small: 0.12, −0.16,
  0.01 and 0.02 (effective sample sizes 48, 86, 61 and 59 days). The HAC and i.i.d. standard errors are
  therefore close.

The secondary analyses are descriptive and not corrected for multiplicity.

### 8.2 Primary endpoint and pooled analyses

| season | B − A NLPD | HAC SE | 95 % CI (block bootstrap) | p | Holm p |
|---|---:|---:|---|---:|---:|
| winter (re-analysis) | −0.0228 | 0.0070 | −0.0377 … −0.0100 | 0.0017 | 0.0035 |
| spring | −0.0349 | 0.0078 | −0.0504 … −0.0195 | 3.4·10⁻⁵ | 1.0·10⁻⁴ |
| summer | −0.0313 | 0.0051 | −0.0405 … −0.0205 | 5.6·10⁻⁸ | 2.2·10⁻⁷ |
| autumn | −0.0220 | 0.0068 | −0.0348 … −0.0075 | 0.0020 | 0.0035 |
| pooled, untouched seasons | −0.0294 | 0.0038 | −0.0366 … −0.0214 | 10⁻¹² | |
| pooled, all four | −0.0278 | 0.0034 | −0.0343 … −0.0208 | 10⁻¹⁴ | |

- **CRPS.** Pooled over the untouched seasons, B − A CRPS is −1.05·10⁻⁶ p.u. (SE 0.19·10⁻⁶), about −0.6 %.
  By season it is −0.40 %, −0.43 % (spring, p = 0.06, CI includes 0), −0.64 % and −0.64 %.
- **Development vs test.** The development estimates of the gain over the matched constant (−0.014, −0.047,
  −0.037, −0.037) were of the same order as the test gains over A. They were not systematically optimistic.

### 8.3 Pooled metrics (A → B)

| season | NLPD | 95 % coverage | 90 % coverage | 50 % coverage | 95 % width (10⁻³ p.u.) | z RMS | z excess kurtosis |
|---|---|---|---|---|---|---|---|
| winter | −6.4830 → −6.5058 | 93.58 → 94.04 % | 89.29 → 89.91 % | 52.15 → 51.89 % | 1.389 → 1.398 | 1.087 → 1.067 | 3.84 → 2.85 |
| spring | −6.6072 → −6.6422 | 94.00 → 94.47 % | 90.13 → 90.59 % | 55.66 → 55.31 % | 1.301 → 1.356 | 1.060 → 1.030 | 4.03 → 3.12 |
| summer | −6.6738 → −6.7051 | 94.20 → 95.24 % | 90.61 → 91.98 % | 57.77 → 58.24 % | 1.270 → 1.317 | 1.027 → 0.983 | 3.99 → 3.85 |
| autumn | −6.6388 → −6.6607 | 94.14 → 94.50 % | 90.13 → 90.15 % | 55.31 → 53.65 % | 1.289 → 1.281 | 1.029 → 1.039 | 2.94 → 3.60 |

MAE and RMSE are identical in all configurations because the mean is shared.

- **Coverage.** A slightly under-covers in the tails and over-covers at 50 %. Its errors are leptokurtic,
  and its central intervals are too wide. B moves the 90 % and 95 % coverage towards nominal in every season
  and lowers the excess kurtosis of z, except in autumn.
- **Level.** z RMS is 1.03–1.09 under A and 0.98–1.07 under B. Neither removes the tail miscalibration that
  the leptokurtic errors cause.

### 8.4 Secondary contrasts: level vs shape

| contrast (NLPD) | winter | spring | summer | autumn |
|---|---:|---:|---:|---:|
| C − A (re-estimated level only) | +0.0037 (p 0.01) | +0.0033 (0.29) | +0.0027 (0.03) | +0.0041 (0.09) |
| B − C | −0.0266 | −0.0382 | −0.0340 | −0.0261 |
| D2 − A (B's shape at A's width) | −0.0209 | −0.0160 | −0.0283 | −0.0197 |
| B − D2 (global width change of B) | −0.0019 (p 0.11) | −0.0189 (p 0.0004) | −0.0029 (p 0.42) | −0.0023 (p 0.11) |
| D1 − A (CV-best class) | −0.0508 | −0.0236 | −0.0492 | +0.0005 (p 0.97) |

All entries without a p-value have p < 0.012.

- **Re-estimating the level does not help.** The direct constant C is worse than A in every season. The
  5-day level estimate is noisier than the GP's 25-day estimate, as in the original winter experiment.
- **The gain comes from the input dependence.** D2 has B's shape but A's mean predictive variance. Its gain
  over A is 92 % (winter), 46 % (spring), 91 % (summer) and 90 % (autumn) of B's.
- **Spring is the exception.** κ = 0.80, so B's mean residual variance is 25 % above A's. That widening
  contributes about half of the spring gain in NLPD and **hurts** CRPS (B − D2 CRPS +0.48·10⁻⁶, p 0.001).
  Summer shows the same CRPS penalty for widening (+0.58·10⁻⁶, p < 10⁻⁴) with almost no NLPD benefit from it.
  The widening helps the log score at the tails and costs sharpness.
- **Parsimony rule.** D1 (CV-best) − B is −0.028 in winter, +0.011 in spring, −0.018 in summer and +0.022 in
  autumn. This is a difference of point estimates; it is not tested. The one-SE rule gave up gains in winter
  and summer and protected against a non-transferring complex class in autumn. In autumn the CV-best class
  re-estimates the level (direct intercept) and gains nothing on the test days. With five folds the
  development data cannot tell these situations apart.

### 8.5 Measured vs unmeasured buses and bus-wise results

| season | B − A NLPD, measured buses | B − A NLPD, unmeasured buses |
|---|---:|---:|
| winter | −0.018 | −0.025 |
| spring | −0.031 | −0.036 |
| summer | −0.032 | −0.031 |
| autumn | −0.024 | −0.021 |

All of these intervals exclude 0.

Bus-wise (daily HAC tests per bus):

- **winter:** B is better on 34 of 43 buses, all 34 with a CI below 0;
- **spring:** better on all 43 buses (36 with a CI below 0);
- **summer:** better on all 43 (43);
- **autumn:** better on all 43 (29).

**No bus in any season has a CI above 0.** The 9 winter buses with a positive point estimate (at most +0.014)
are the contiguous block of pandapower buses 35–43 (SimBench `Bus 36` … `Bus 44`).

### 8.6 Operating conditions

The thresholds are frozen from each season's development steps. Reverse flow is defined at the transformer
(`res_trafo.p_hv_mw < 0` in the clean power flow).

The aggregated definition (sum of target-bus injections) marks every transformer reverse-flow step. It also
marks 3, 34, 35 and 25 additional steps per season, at which net LV generation does not quite cover the
network losses and the transformer still imports. The stratum results of both definitions agree closely:
the largest difference is 0.008 nats, in winter (+0.228 vs +0.220).

B − A NLPD by stratum (95 % block-bootstrap CI over days; n = time steps):

| stratum | winter | spring | summer | autumn |
|---|---|---|---|---|
| reverse flow (trafo) | **+0.228** (−0.052 … 0.357; n 86, 9 d) | −0.023 (−0.052 … 0.016; n 1392) | −0.018 (−0.036 … −0.003; n 1590) | −0.004 (−0.048 … 0.037; n 620) |
| no reverse flow | −0.027 | −0.039 | −0.036 | −0.024 |
| high PV | +0.038 (−0.000 … 0.076; n 606) | −0.026 (n.s.) | −0.027 (CI < 0) | −0.010 (n.s.) |
| low load | −0.021 (n.s.) | −0.086 | −0.088 | −0.100 |
| medium load | +0.006 (n.s.) | **+0.021** (0.005 … 0.042) | **+0.031** (0.013 … 0.052) | **+0.036** (0.017 … 0.054) |
| high load | −0.057 | −0.045 | −0.036 | −0.005 (n.s.) |
| low min. voltage | −0.050 | +0.001 (n.s.) | +0.003 (n.s.) | **+0.028** (0.003 … 0.078) |
| 00–06 h | −0.021 (n.s.) | −0.102 | −0.102 | −0.113 |
| 18–24 h | −0.034 | +0.003 (n.s.) | +0.020 (n.s.) | +0.031 (n.s.) |

**Reverse power flow.**

- **Winter.** The failure of the original winter B under reverse flow reappears unchanged: it is the same
  model. Only 2 of the 480 winter variance-model steps have reverse flow (the 25 GP-training days have 76
  more). The anchored `v_mean` slope therefore narrows the intervals at the high voltages of reverse-flow
  steps, exactly where the errors are large.
- **Untouched seasons.** In spring, summer and autumn, B does **not** fail under reverse flow. Their
  variance-model days contain 131, 166 and 16 reverse-flow steps, and their selected features (`p_sum`,
  `q_sum`, `log_v_lat`) do not narrow the intervals at high voltage. The gains under reverse flow are
  smaller than without it and significant only in summer.

**Where B helps and where it hurts.**

- **Gains.** The large gains are at night and at low load (−0.09 to −0.11 in the untouched seasons). There
  A's interval is too wide (z RMS under A 0.62–0.71 at low load) and B narrows it.
- **Medium load.** A is nearly calibrated there (z RMS 1.05–1.07). B's mean log multiplier is close to 0
  (−0.02 to +0.07) and z RMS hardly changes (1.06–1.10). The within-stratum variation that B adds to σ
  therefore does not follow the errors, and costs log score.
- **Low voltage.** A is too narrow there (z RMS 1.19, 95 % coverage 91–92 %). B widens on average (mean log
  multiplier +0.13 to +0.22), but z RMS only falls to 1.14–1.15 and coverage to 92.5–92.8 %. The widening
  does not reach the steps with the large errors. In autumn the net effect is a loss.

### 8.7 Variance components, temporal variability of σ and the error–σ relation

| | winter | spring | summer | autumn |
|---|---|---|---|---|
| latent share of predictive variance, A → B | 5.4 → 5.2 % | 8.5 → 7.0 % | 10.0 → 8.1 % | 10.4 → 9.9 % |
| within-day SD of log σ, A → B | 0.032 → 0.109 | 0.060 → 0.270 | 0.077 → 0.215 | 0.081 → 0.208 |
| across-day SD of daily mean log σ, A → B | 0.007 → 0.041 | 0.018 → 0.107 | 0.016 → 0.076 | 0.020 → 0.110 |
| Spearman(\|e\|, σ) within bus, median, A → B | 0.07 → 0.17 | 0.18 → 0.24 | 0.23 → 0.27 | 0.23 → 0.25 |
| ENCE, A → B | 0.087 → 0.069 | 0.071 → 0.054 | 0.049 → 0.039 | 0.052 → 0.041 |
| B/A multiplier, 1st–99th percentile | 0.65–1.71 | 0.41–6.34 | 0.53–3.34 | 0.43–3.47 |

- **Latent variance is small.** The latent GP variance is 5–10 % of the predictive variance. The residual
  variance dominates, which is why its modelling matters.
- **Daily profile.** B makes σ vary 2.6–4.5 times more within a day. In spring, summer and autumn the mean
  multiplier has a clear profile: 0.6–0.8 at night, 1.4–2.5 around midday.
- **Better ranking of errors.** The rank association between |e| and σ rises in every season, and the
  expected normalized calibration error (ENCE) falls by 20–25 %.

### 8.8 Input dependence vs global width adjustment

Two pieces of evidence separate input dependence from a global width change: the D2 contrast (§8.4) and a
model-free check (`input_dependence_check.csv`, `figures/input_dependence.png`). The check bins the test
steps by deciles of B's predicted variance ratio and compares A's mean z² in each decile with that ratio. If
w_B(x) captured the input dependence perfectly, z² under A would equal the predicted ratio.

| decile of predicted ratio | 1 | 2 | 3 | 5 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| spring: ratio / z²_A / z²_B | 0.49 / 0.46 / 0.99 | 0.59 / 0.61 / 1.03 | 0.68 / 0.67 / 0.99 | 0.88 / 1.20 / 1.37 | 1.36 / 1.41 / 1.03 | 1.67 / 1.52 / 0.92 | 2.88 / 1.88 / 0.71 |
| summer | 0.60 / 0.41 / 0.68 | 0.70 / 0.53 / 0.76 | 0.78 / 0.73 / 0.93 | 0.97 / 1.07 / 1.10 | 1.33 / 1.33 / 1.00 | 1.52 / 1.44 / 0.95 | 1.87 / 1.41 / 0.75 |
| autumn | 0.51 / 0.44 / 0.84 | 0.61 / 0.62 / 1.02 | 0.70 / 0.75 / 1.07 | 0.88 / 1.07 / 1.22 | 1.20 / 1.38 / 1.15 | 1.39 / 1.33 / 0.96 | 2.01 / 1.35 / 0.70 |
| winter | 0.73 / 0.72 / 1.01 | 0.79 / 0.73 / 0.92 | 0.85 / 1.05 / 1.23 | 0.96 / 1.04 / 1.08 | 1.16 / 1.44 / 1.24 | 1.25 / 1.50 / 1.20 | 1.45 / 2.00 / 1.36 |

**Findings.**

1. **The input dependence is real in every season.** A's z² rises monotonically over most deciles (Spearman
   ρ between the predicted ratio and z²_A: 0.16, 0.20, 0.22, 0.21). Most of B's gain survives when the global
   width is matched (D2). B is therefore not merely a global rescaling.
2. **The narrowing side is well calibrated.** In the lower 3–4 deciles of spring, summer and autumn, the
   predicted ratio matches A's z² closely (0.49 vs 0.46 and 0.68 vs 0.67 in spring).
3. **The widening side is over-steep.** In spring, summer and autumn, A's z² saturates at about 1.3–1.9 in the
   upper deciles, while B keeps increasing the variance (top-decile ratio 2.9, 1.9 and 2.0). B therefore
   over-widens its widest intervals: z² under B is 0.70–0.75 in the top decile. The log-linear multiplier
   extrapolates a relation that flattens. Spring's unpenalized slopes are the extreme case.
4. **The middle is under-dispersed in both.** Around ratio ≈ 1 (deciles 4–7), z² is about 1.1–1.4 under both
   A and B. B does not repair the level miscalibration of intermediate operating points. This matches the
   medium-load and low-voltage losses in §8.6.
5. **Winter is different.** There, B is too *flat*: z²_A rises to 2.0 in the top decile while B predicts 1.45
   (log-log slope 1.42 > 1). The winter penalty (λ = 0.1) shrinks the `v_mean` slope.

These are post-hoc observations about the frozen models. They were not used to change anything and are
listed as limitations (§11).

### 8.9 Cross-season comparison

- **The direction of the main effect is the same in all four seasons.** The size differs by a factor of 1.6
  (−0.022 to −0.035).
- **The selected variance models are not the same.** Their features and signs differ (§7). A single
  cross-season model would therefore have to be justified separately; this experiment does not test one.
- **Robust across seasons:**
  - anchoring (the GP's level is better than a 5-day refit);
  - narrowing at night and low load;
  - a gain at most buses, measured and unmeasured.
- **Season-specific:** the reverse-flow behaviour (winter only), the size of the global widening (spring) and
  the value of the parsimony rule.

## 9. Winter: original vs corrected models

The corrected protocol selected **the same** winter B (`shared | v_mean | anchored | λ_shared 0.1`) and
the same C as the original experiment.

- **Penalty.** The CV minimum of the shared `v_mean` path is at λ = 0.1, the value the original
  "largest within one SE" rule picked on the truncated grid.
- **Feature subsets.** The exhaustive 63-subset search again preferred `v_mean` as the simplest class
  within one SE.

The comparison on the 61 winter test days (`overall/winter_original_vs_corrected_*`):

- **Shared arrays.** The truth, GP mean, latent variance and w0 of the two runs agree: maximum differences
  are 2.3·10⁻⁹ p.u., 1.2·10⁻⁹ p.u., a relative 2.2·10⁻⁷ and a relative 6·10⁻¹⁰. The GP was refitted
  from its development data in a separate code path.
- **Models.** The B multipliers correlate at 1.000.
- **Metrics.** All metrics agree to the precision reported. Corrected − original NLPD is −3·10⁻¹⁰
  (p = 0.29).
- **Primary endpoint.** B − A is −0.0228 nats in both, the same value the original report gives for its
  test days.

**Interpretation.**

- The corrected, development-only protocol arrives at the original winter model. The original *selection*
  is therefore reproducible without test information, given the six pre-defined features and the corrected
  penalty rule.
- This does **not** make the winter test result an independent validation:
  - the winter test days were inspected, so a confirmation on them is not out-of-sample evidence;
  - the protocol designer knew the original winter test results when writing protocol v2 (§2.2), and the
    switch to the CV-minimum penalty rule happens to reproduce the original penalty;
  - the original violation stays a fact of the record (deviation document).

  The confirmatory evidence of this report is in spring, summer and autumn.

## 10. What worked and what did not

**Worked.**

- An anchored, shared, log-linear residual-variance model learned on five held-out days improved the NLPD of
  every season. In the three untouched seasons the improvement was Holm-significant, with CRPS gains of
  0.4–0.6 % and modest width changes (−0.6 % to +4.2 %).
- The gain comes mainly from redistributing width over operating conditions (D2), not from re-estimating
  the level (C is worse than A).
- The gain was consistent across buses: no bus is significantly worse in any season.
- Development-day estimates of the gain were not over-optimistic.
- The isolation, freeze and single-evaluation workflow ran as specified. The GP and the frozen models were
  reproduced from their records before any test prediction.

**Did not work, or only partly.**

- **Winter reverse flow.** B fails under reverse flow (unchanged from the original experiment).
- **Medium load and low voltage.** B is worse on medium-load steps in the three untouched seasons, and at
  low voltage in autumn.
- **Over-widening.** The widening side of the multiplier is too steep in spring, summer and autumn. The
  widest intervals are over-dispersed (z² ≈ 0.7).
- **Spring.** The spring model (unpenalized, 3 features) is the most aggressive. Half of its NLPD gain is a
  global widening that costs CRPS.
- **Level miscalibration.** The miscalibration of intermediate operating points remains (z² ≈ 1.1–1.4
  around ratio 1).
- **Parsimony rule.** The one-SE rule over classes was neither consistently right nor consistently wrong.
- **Spring CRPS.** The CRPS gain in spring is not significant (p = 0.06).

## 11. Limitations

1. **Winter is not independent evidence.** The winter test days were inspected and fully evaluated before.
   The winter numbers here are a re-analysis, and re-running winter does not remove the protocol violation.
2. **Independence of the other seasons.** Spring, summer and autumn were never loaded in this repository
   before the evaluation. The upstream GP design (PhI-GPR) was, however, developed with all seasons
   evaluated. The protocol designer also knew the winter test results: that `v_mean` helps, that B fails
   under reverse flow, and that the level is miscalibrated. Some influence of that knowledge on protocol v2
   (notably the CV-minimum penalty rule, which reproduces the winter choice) cannot be excluded.
3. **Five variance-model days per season.**
   - The selection rests on 5 folds, and the one-SE sets are large (26–270 of 378–567 classes).
   - Feature ranges are narrow. B's features are clipped on at most 1.2 % of test steps, but D1's `p_min`
     in autumn on 10.9 %.
   - Reverse flow is nearly absent in the winter and autumn development days (2 and 16 of 480 steps).
4. **Functional form.** The log-linear multiplier cannot saturate. §8.8 shows that the true relation
   flattens at the widening end. A saturating or piecewise form would probably do better there. It was not
   tried, because choosing it now would use test-derived knowledge.
5. **Features.** No time-of-day, reverse-flow or PV features were added, deliberately (§2.2). Their absence
   probably limits the gains at intermediate operating points and in winter reverse flow.
6. **Two-stage design.** The mean and the latent variance are those of the homoscedastic GP. A jointly
   heteroscedastic GP would also re-weight the mean; this experiment cannot say how much that would matter.
7. **Marginal scores only.** Errors are strongly common-mode across buses. The scores here are marginal, so
   joint (multivariate) calibration is outside the scope.
8. **Simulated measurements.** SimBench profiles with simulated measurement noise (the pilot's seeds); one
   network. Transfer to real measurement data is untested.
9. **Inference.** The HAC and block-bootstrap inference assumes approximately stationary daily differences
   within a season. The strata are reported without multiplicity correction. Strata with few steps
   (winter reverse flow: 86 steps on 9 days) have wide intervals.

## 12. Verification

The automated tests (`tests/test_seasonal_isolation.py`, `tests/test_seasonal_models.py`; 143 tests in the
full suite pass) check:

- **Isolation.**
  - Development splits contain no test day.
  - Development requests with test days and locked test requests are refused, and unlocking is impossible
    inside the development phase.
  - The power flow checks the request before computing.
  - An AST scan finds no test-role names or earlier-result paths in the development modules.
  - A recording fake power flow sees development days only, and the development phase reads only its own
    paths.
  - The development artifacts and the power-flow caches hold development days only.
- **Freeze.**
  - The protocol hash matches.
  - `verify_freeze` passes, and no evaluation file was added at or before the freeze commit; the pathspec
    has a regression test.
  - The evaluation refuses to run without a verified freeze.
- **Model.**
  - An anchored model without slope reproduces w0 exactly.
  - The frozen reconstruction stays positive and bounded beyond the development range.
  - Units: w0 = s²·w^norm, and the decomposition deviation is below 10⁻⁹.
  - The frozen parameters reproduce the development w_B, w_C and w_D1, and a refit reproduces the
    parameters.
  - C is the direct constant, and B **replaces** w0 rather than adding to it.
- **Selection.**
  - The rule reproduces B and D1 from the stored class and CV tables.
  - Every class sits at its CV-optimal penalty on the full path.
  - Each season is selected on its own days.
  - The ZI treatment is identical in every season.
- **Inference helpers.** HAC, Holm and the stratum ratio bootstrap behave as expected.
- **Evaluation.**
  - Means and latent variances are identical across configurations, and A equals w0 in the exported
    predictions.
  - The GP reproduction and decomposition checks hold, and the ZI check passes on the test steps.
  - D2 matches A's mean variance and equals κ·w_B, all variances are positive, and the exported predictions
    cover exactly the test days.
  - The strata use the frozen thresholds.
- **Earlier experiments.** `results/heteroscedastic/`, `results/winter/`, the original selection,
  variance-model and pipeline code are byte-identical to `f970cf7`. The original winter dashboard is
  unchanged.

## 13. Reproduction

```bash
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py develop --season all   # about 1-2 h per season on 4 cores
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py freeze                 # then commit FREEZE.json
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py evaluate               # about 10 min, refuses without a verified freeze
.venv/bin/python scripts/run_seasonal_heteroscedasticity.py present                # figures, dashboard, REPORT.md
.venv/bin/python -m pytest tests/test_seasonal_isolation.py tests/test_seasonal_models.py
```

## References

The full list is in `docs/seasonal_heteroscedasticity_protocol.md`. Cited here in addition:

- Gneiting, T., Raftery, A. E., Westveld, A. H., Goldman, T. (2005). Calibrated probabilistic forecasting
  using ensemble model output statistics and minimum CRPS estimation. *Monthly Weather Review* 133(5),
  1098–1118.
- Levi, D., Gispan, L., Giladi, N., Fetaya, E. (2022). Evaluating and calibrating uncertainty prediction in
  regression tasks. *Sensors* 22(15), 5540.
