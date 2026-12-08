# Two-stage GPR with held-out squared-residual variance: pre-registered protocol

Status: written and committed **before** any test-day prediction of this
experiment was computed. Season: winter. Quantity: voltage magnitude |V| at
all 43 non-reference buses. Any later deviation from this document is listed
in the report under "Deviations from the protocol".

The 61 winter test days were already scored in earlier experiments of this
repository (calibration pilot, heteroscedasticity experiments). This
evaluation is therefore **exploratory**, not a confirmatory first look at
untouched data. No test data is used for training, hyperparameter selection,
the positivity safeguard, the choice of figures or any other model decision.

## 1. Reused, unchanged

* Network `1-LV-semiurb4--2-sw`, bus identity and order, sensor placement
  (30 %, seed 42), measurement set P/Q/|V|, measurement-noise model and the
  day-seeded noise realizations (`TRAIN_NOISE_SEED` for the 30 original
  training days, `TEST_NOISE_SEED` for the test days).
* Clean seasonal AC power-flow ground truth (`ground_truth.py`, cached).
* The original 30/61 day split (`timeline.seasonal_train_test_split`).
* The GP: shared-kernel GPyTorch GP, then the per-output-noise GP
  (`ScaleKernel(RBF)` shared by all outputs, one learned White-Noise level
  `w_i` per output, `alpha = 1e-10`) warm-started from it, input
  `StandardScaler` and per-output target normalization fitted on the training
  rows only (`pipeline.fit_gp`, `models/`).
* Scores from `scoring.py` (Gaussian NLPD, closed-form CRPS, central-interval
  coverage/width; 95 % interval `mu +- 1.96 sigma`).

Not used: the pilot's variance scaling and residual correlation, the
log-linear heteroscedastic variance model, its feature selection, and every
parameter learned in those experiments. Nothing of those experiments or their
results is modified.

## 2. Inputs: zero-injection treatment

`two_stage/zero_injection.py` is a byte-identical copy of
`heteroscedastic/zero_injection.py` at commit `e902c52`. Zero-injection (ZI)
buses are identified from topology and connected elements only and verified
against the clean power flow; expected: buses 2, 15, 18, 38 (2 and 15 carry a
sensor). The original noise is drawn first, unchanged; then the P and Q
columns of measured ZI buses are replaced by exact zeros and exact-zero P/Q
columns are added for unmeasured ZI buses. No artificial noise is added to
these columns; every |V| measurement (including those of ZI buses 2 and 15)
and every other P/Q measurement keeps its original noisy value. The same
treated inputs are used by every model below.

## 3. Split of the 30 development days

The 30 original training days in season order are split with the existing
deterministic block-centre rule (`timeline.block_centre_days`), now with 15
blocks of 2 days. The block centres (lower middle = first day of each pair)
form the **residual set** (GP2 training); the other day of every pair forms
the **GP1 set**:

| Set | Days of year (2016) |
|---|---|
| GP1 training (15) | 4, 10, 17, 23, 29, 35, 41, 48, 54, 60, 341, 347, 354, 360, 366 |
| Residual generation / GP2 training (15) | 1, 7, 13, 20, 26, 32, 38, 44, 51, 57, 338, 344, 350, 357, 363 |
| Test (61, unchanged) | all other winter days |

Both development sets hold 10 Jan–Feb and 5 December days. The rule is
calendar-only. Every day keeps the measurement-noise realization it has as an
original training day.

## 4. Methods

Notation: bus `i`, timestep `t`, inputs `x_t` (ZI-treated measurements),
truth `y_it` (clean |V|).

### 4.1 GP1 (voltage estimation)

The existing per-output-noise GP (procedure of `pipeline.fit_gp`) trained on
the 15 GP1 days: predictive mean `mu1_i(x)`, latent variance `v_lat,i(x)`,
learned White Noise `w_i`. GP1 is then frozen: its checkpoint is written, its
SHA-256 is recorded, and it is never refitted or changed. All later GP1
predictions come from this frozen model.

### 4.2 GP2 (conditional squared prediction error)

1. Frozen GP1 predicts the 15 residual days (never seen by GP1).
2. Targets `z_it = (y_it - mu1_i(x_t))^2` (p.u.^2), one column per bus,
   bus order identical to GP1.
3. GP2 is a second, independent instance of the same per-output-noise
   architecture: `ScaleKernel(RBF)` shared by the 43 outputs, one learned
   White-Noise level per output, warm start from a shared-kernel GP fitted on
   the same rows, default `KernelSpec` bounds and start values, L-BFGS-B
   type-II maximum likelihood. Inputs: the same ZI-treated measurements.
   GP2 has its own `StandardScaler` and its own per-output target
   normalization, both fitted on the residual days only. Its
   hyperparameters are learned only from the residual-day data; nothing is
   copied from GP1.
4. Its posterior mean `m2_i(x)` estimates `E[(y_i - mu1_i(x))^2 | x]`, the
   conditional mean squared prediction error of the frozen GP1. The raw
   squared residual is modelled (no log transform): the log of a single
   squared Gaussian residual is biased (`E[log chi2_1] = -1.27`) and would
   estimate a geometric rather than an arithmetic mean; `E[z | x]` is the
   quantity the predictive variance must match. GP2's Gaussian likelihood is
   a working likelihood for a non-negative, skewed target; its posterior
   mean is used as a kernel smoother of `z`, its posterior variance is not
   used.

### 4.3 Positivity safeguard

A Gaussian-likelihood GP has no positivity constraint, so `m2_i(x) <= 0` is
possible. The delivered variance is

    v_C,i(x) = max(m2_i(x), v_floor,i),   v_floor,i = w_min * s1_i^2

with `w_min = 1e-8` the lower bound of the White-Noise level (normalized
units) in the repository's `KernelSpec`, and `s1_i` the training standard
deviation of bus `i` used by GP1's output normalization. `v_floor,i` is the
smallest predictive variance the existing GP infrastructure can represent for
bus `i` (`v_lat >= 0`, `w_i >= w_min`); it is a numerical representability
limit (standard-deviation floor `1e-4 * s1_i`, about three orders of
magnitude below the typical |V| prediction error), not a calibration device,
and it is fixed here without looking at any residual. The number and
fraction of predictions where the floor is active are reported for the
residual days, the GP1 days and the test days. If the floor is active on
test predictions, NLPD is additionally reported without them (sensitivity
only; the primary scores include them).

### 4.4 Final predictive distribution and its assumption

Both GPs receive the same measurement inputs. Model C delivers
`N(mu1_i(x), v_C,i(x))`, standard deviation `sqrt(v_C,i(x))`. GP1's latent
variance, GP1's White Noise and GP2's posterior variance are **not** added:
the held-out squared residual already contains GP1's estimation error,
its noise-like error and its conditional bias, so `m2` targets the total.
Because `E[(y - mu1)^2 | x] = Var(y | x) + b(x)^2` with conditional bias
`b(x) = E[y | x] - mu1(x)`, the Gaussian centred at `mu1` matches the
conditional second moment but is the correct conditional distribution only
if `b(x) = 0` and the error is Gaussian. It is treated as an approximation.

### 4.5 Configurations

| Model | GP1 training | GP2 training | Mean | Delivered variance |
|---|---|---|---|---|
| A | 30 days (GP1 + residual days) | none | its own GP mean | `v_lat + w_i` (original GPR) |
| B | 15 GP1 days | none | `mu1` | `v_lat + w_i` (original GPR) |
| C | 15 GP1 days (same frozen GP1 as B) | 15 residual days | `mu1` (bit-identical to B) | `v_C` |

All three use the same ZI-treated inputs, the same measurement noise and the
same 61 test days. A uses the identical `fit_gp` procedure on all 30 days.

## 5. Relation to the literature (what this is and is not)

* Kersting et al. (ICML 2007), most likely heteroscedastic GP (MLHGP): GP1
  on the training data, sampling-based log noise-level estimates at the
  **training** inputs, GP2 on those log values, a heteroscedastic GP refitted
  with them, iterated EM-like (not guaranteed to converge).
* Zhang & Ni (2020), IMLHGP (IEEE TSP 68, 3450-3460,
  doi:10.1109/TSP.2020.2997940): replaces the MLHGP empirical noise estimate,
  described as biased, by an approximately unbiased estimate from moments of
  "Bayesian residuals" (method of moments) and needs only two standard GP
  fits, no EM iteration; IMLHGP2 is the variant based on the second moment
  (squared residual). The target there is the input-dependent **noise
  level**; residuals are formed on the **same training data** as GP1.
* Hernandez-Orallo (2014), probabilistic reframing (ACM TKDD 8(4), art. 17,
  doi:10.1145/2641758): a crisp regression model is turned into a normal
  conditional density with the crisp prediction as mean and a conditional
  variance from lightweight "enrichment" methods, which is then used for
  cost-sensitive reframing.

This experiment is **not** a reproduction of IMLHGP2. Differences: (i)
residuals come from 15 days GP1 never saw (split-sample), not from GP1's
training data; (ii) the target is the total conditional squared prediction
error of a frozen GP1, not an aleatoric noise level, so no latent variance is
added and no moment-to-noise correction factor is applied; (iii) no Bayesian
residual (no GP1 posterior uncertainty inside the residual); (iv) GP1 is not
refitted as a heteroscedastic GP; (v) the targets here are clean power-flow
states, so the "noise" is model and input-noise error, not observation noise.
The approach is closest to residual-based variance enrichment of a fixed
point predictor, with a GP over the full measurement vector as the second
model. Limitation: the full texts of the two papers could not be retrieved
from this environment; the statements above rest on their abstracts and
search-indexed excerpts, and details beyond them (e.g. the exact IMLHGP
correction factor, transformation of the GP2 targets) are not claimed.

## 6. Evaluation (test days; all pre-specified)

Scopes: all 43 buses, the 30 unmeasured buses, the 13 measured buses.
Models A, B, C; B vs C is the primary comparison (identical means).

1. **Accuracy:** MAE, RMSE, bias.
2. **Marginal probabilistic scores:** central-interval coverage and mean
   width at 50, 80, 90, 95, 99 %; mean NLPD (and median NLPD); CRPS; RMS of
   `z = (y - mu)/sigma`; RMS predicted sigma; reliability curve (empirical vs
   nominal coverage for 5 %, 10 %, ..., 95 %, 99 %).
3. **Uncertainty for B vs C:** paired day-block bootstrap (61 test days
   resampled with replacement, 2 000 resamples, seed 20261208) of the
   differences C - B in NLPD, CRPS and |coverage95 - 0.95|, per scope; per-bus
   win counts.
4. **Per-bus calibration:** per bus RMS z, coverage 50/90/95 %, NLPD, CRPS;
   summaries mean |log RMS z| and mean |coverage95 - 0.95| over buses.
5. **Daily calibration:** per test day and scope RMS z and coverage 95 %;
   summaries mean |log RMS z| over days and the fraction of days with RMS z in
   [0.8, 1.25]; Spearman correlation over days between daily RMS sigma and
   daily RMSE (per scope and per bus).
6. **Temporal variability and error relation:** per bus the coefficient of
   variation of sigma over test timesteps, the P95/P5 ratio of sigma and the
   Spearman correlation between sigma_t and |e_t|; summaries over buses.
7. **Calibration curves:** (a) pooled: predictions of a scope binned into
   10 equal-count bins of predicted sigma, RMS sigma vs RMSE per bin;
   (b) within bus: each bus's test predictions binned into its own sigma
   deciles, squared errors and variances pooled over buses per decile.
   Expected normalized calibration error ENCE = mean over bins of
   |RMS sigma - RMSE| / RMS sigma.
8. **Matched-prediction analysis:** for each bus, all pairs of test timesteps
   whose predicted means differ by at most `delta_i = 0.1 * RMSE_dev,i`,
   `RMSE_dev,i = sqrt(mean_t z_it)` on the residual days (development data).
   B and C share the same pairs. Within a pair the member with the larger
   predicted sigma is "high". Reported per model, pooled over buses (pairs
   weighted equally) and as the median over buses: pairwise discrimination
   (concordance `P(|e_high| > |e_low|)`, ties 1/2; 0.5 = no information),
   predicted uncertainty ratio `sqrt(sum sigma_high^2 / sum sigma_low^2)` and
   realized RMSE ratio `sqrt(sum e_high^2 / sum e_low^2)`, overall and in
   strata of the pair's sigma ratio [1, 1.1), [1.1, 1.25), [1.25, 1.5),
   [1.5, 2), [2, inf). Sensitivity: pairs from different days only. Model A
   (own means, own pairs) is reported alongside.
9. **Representative daily plots:** test days with the minimum, median (31st
   of 61) and maximum daily mean of the summed noisy measured active-power
   inputs; buses: the unmeasured buses with the largest and the smallest
   `RMSE_dev,i` and the measured bus with the largest `RMSE_dev,i`. Truth,
   means and 95 % bands of A, B, C; sigma time series with |error|.
10. **Runtime:** wall-clock fit time of A, GP1 and GP2 (including the
    shared-kernel warm-start fit) and test inference time of A, B and C
    (C = GP1 + GP2 inference).

**Reading of the results (fixed in advance).** GP2 is judged to deliver
*better-calibrated* uncertainty if, against B, coverage is closer to nominal
across levels, RMS z is closer to 1 in pooled, per-bus and daily terms, and
ENCE is lower. It is judged *more informative* if the within-bus association
between sigma and realized error is stronger (Spearman, within-bus
calibration curve spread) and, at matched means, the concordance is above
both 0.5 and B's while the realized RMSE ratio follows the predicted ratio.
Larger sigma variability without higher concordance or without realized
ratios that follow the predicted ones counts as variability, not
information. NLPD and CRPS differences with day-bootstrap intervals that
exclude 0 summarize the overall effect.

## 7. Validation checks (pipeline stops if one fails)

* Day sets disjoint; GP1 + residual days = the 30 original training days;
  test days = the 61 original test days; GP1 and GP2 training rows contain
  only their own days; no test day in any training matrix.
* Noise realizations: rows of the 15-day matrices equal the corresponding rows
  of the 30-day matrix (same seed per day); ZI-treated |V| columns equal the
  original noisy columns.
* ZI: identified buses = 2, 15, 18, 38, verified against the power flow;
  their P/Q inputs exactly 0 in every dataset; every scaler maps them to
  exactly 0.
* Bus alignment: GP1, GP2 and the target matrices use the layout's target
  bus order.
* GP1 frozen: checkpoint hash unchanged after GP2 training; predictions of
  the reloaded checkpoint bit-identical to the ones used.
* Means of B and C bit-identical.
* All delivered variances finite and strictly positive; floor activations
  counted.

## 8. Order of operations

1. Development stage: data, GP1, Model A, residuals, GP2, development
   diagnostics (residual days and GP1 days only), checkpoints and a frozen
   record (hashes, floors, `delta_i`, selected buses) are written. No test
   matrix is built.
2. The frozen record is committed.
3. Test stage: loads the frozen checkpoints, builds the test inputs, predicts,
   validates and scores.
