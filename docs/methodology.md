# Methodology

Notation for one season and one target (|V| or θ_rel): buses `i = 1..43` in the
GP output order, timesteps `t`; `y_it` clean power-flow truth, `μ_it` and
`σ_it` the predictive mean and standard deviation of the per-output-noise GP
(latent variance + learned `w_i`, physical units).

## 1. Split

The 30 PhI-GPR training days of the season (unchanged) are ordered by season
order (Jan–Feb, then December), cut into 5 consecutive blocks of 6
(`numpy.array_split`) and the lower-middle day of each block is held out for
calibration (winter: 7 Jan, 26 Jan, 13 Feb, 3 Dec, 22 Dec 2016). The GP is
trained on the other 25 days. The test days are the original PhI-GPR test days.
The calibration days keep the noisy inputs they have as original training days
(`TRAIN_NOISE_SEED`); this is checked by the reproduction stage. The rule uses
the calendar only.

## 2. Variance scaling

`z_it = (y_it − μ_it) / σ_it` on the calibration days. Model
`σ^cal_it = a_i σ_it`, means unchanged.

* **Global:** `a² = mean_{i,t} z_it²` (Gaussian MLE = minimizer of the
  calibration-day NLPD).
* **Per bus, regularized:** `l_i = log mean_t z_it²`, `g = log a_global²`.
  The sampling variance of `l_i` is estimated by a delete-one-day jackknife
  (whole days, so within-day autocorrelation is respected) and pooled over
  buses (`v`). Between-bus variance `τ² = max(0, mean_i (l_i − g)² − v)`
  (method of moments). `log a_i² = g + λ (l_i − g)`, `λ = τ² / (τ² + v)`.
* **Selection:** leave-one-calibration-day-out mean NLPD of raw, global and
  per-bus scaling; per-bus is chosen only if its paired gain over global exceeds
  one standard error. The chosen factors are applied unchanged to the test days.

## 3. Residual correlation and joint covariance

`u_it = z_it / a_i` on the calibration days, columns scaled to unit mean square,
`R = Uᵀ U / n` (about zero: the GP mean is kept). Ledoit–Wolf shrinkage towards
the identity (`sklearn.covariance.LedoitWolf(assume_centered=True)`) gives
`C = (1 − δ) R + δ I`. Because Ledoit–Wolf assumes independent rows, the
intensity is floored by a leave-one-day-out choice of δ (joint Gaussian log
score on a grid with 0 and 1e-6…1); `δ = max(δ_LW, δ_CV)`. Eigenvalues below 1e-6 are
floored and the diagonal is reset to 1. Joint predictive covariance:
`Σ_t = D_t C D_t`, `D_t = diag(a_i σ_it)`. |V| and θ have separate 43 × 43
matrices; their cross-correlation is not modelled.

## 4. Scores

Marginal: MAE, RMSE, bias, coverage of the central 50/90/95 % intervals (95 %:
`μ ± 1.96σ`, bounds inside, as PhI-GPR), mean interval width, statistics of `z`,
Gaussian NLPD and closed-form CRPS; pooled, per bus, per day and per day × bus,
for the scopes `unmeasured_only` and `all_predicted_buses`.

Joint, per timestep, for `raw σ + independent`, `calibrated σ + independent`
and `calibrated σ + C`:

* joint NLPD `½ [d log 2π + log|Σ_t| + rᵀ Σ_t⁻¹ r]`;
* Mahalanobis `m_t² = rᵀ Σ_t⁻¹ r`, compared with `χ²_d`: mean, joint central
  region coverage `P(m² ≤ χ²_{d,α})`, KS statistic of the PIT `F_{χ²_d}(m²)`;
* energy score (1 000 Monte Carlo draws, common random numbers across models);
* variogram score of order 0.5 with the exact Gaussian `E|X_i − X_j|^p`.

The unmeasured-only scope uses the corresponding 30 × 30 sub-block.

Derived quantities: the difference `x_a − x_b` along each of the 42 lines has
variance `σ_a² + σ_b² − 2 C_ab σ_a σ_b`; it is scored like a marginal.

## 5. Physical consistency

The PhI-GPR steps 1–3 are applied to the GP mean state of every test timestep:
the 44-bus state (reference bus set point, `va = θ_rel + θ_offset`), nodal
injections `S = V conj(Ybus V)` and the mismatch against `−res_bus`. A
ground-truth recalculation must stay below 1e-6 MW/Mvar, and line currents from
true voltages must reproduce the logged `res_line` (1e-9 kA). Line loading is
also evaluated from the mean state.

Uncertainty propagation (new): 200 joint state samples per timestep from each
uncertainty model (|V| and θ sampled independently of each other, reference bus
fixed) are pushed through the same equations; the central 95 % sample interval
and the sample CRPS of `P_i`, `Q_i` and line currents are scored against the
power-flow truth.
